/*
 * Copyright 2026 Raghav Aggarwal
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package com.github.raghav;

import static org.apache.tez.dag.api.client.DAGStatus.State;

import java.util.Map;
import java.util.StringTokenizer;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.conf.Configured;
import org.apache.hadoop.fs.FileSystem;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.IntWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.lib.input.TextInputFormat;
import org.apache.hadoop.mapreduce.lib.output.TextOutputFormat;
import org.apache.hadoop.util.Tool;
import org.apache.hadoop.util.ToolRunner;
import org.apache.hadoop.yarn.api.records.LocalResource;
import org.apache.hadoop.yarn.api.records.LocalResourceType;
import org.apache.hadoop.yarn.api.records.LocalResourceVisibility;
import org.apache.hadoop.yarn.api.records.URL;
import org.apache.tez.client.TezClient;
import org.apache.tez.dag.api.DAG;
import org.apache.tez.dag.api.Edge;
import org.apache.tez.dag.api.ProcessorDescriptor;
import org.apache.tez.dag.api.TezConfiguration;
import org.apache.tez.dag.api.Vertex;
import org.apache.tez.mapreduce.input.MRInput;
import org.apache.tez.mapreduce.output.MROutput;
import org.apache.tez.mapreduce.processor.SimpleMRProcessor;
import org.apache.tez.runtime.api.ProcessorContext;
import org.apache.tez.runtime.library.api.KeyValueWriter;
import org.apache.tez.runtime.library.api.KeyValuesReader;
import org.apache.tez.runtime.library.conf.OrderedPartitionedKVEdgeConfig;
import org.apache.tez.runtime.library.partitioner.HashPartitioner;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

public class ZkStandaloneWordCount extends Configured implements Tool {
  private static final Logger LOG = LoggerFactory.getLogger(ZkStandaloneWordCount.class);
  private static final String ZK_ADDRESS = "localhost:2181";

  public static void main(String[] args) throws Exception {
    var conf = new Configuration();
    int exitCode = ToolRunner.run(conf, new ZkStandaloneWordCount(), args);
    System.exit(exitCode);
  }

  @Override
  public int run(String[] args) throws Exception {
    if (args.length != 3) {
      System.err.println("Usage: ZkStandaloneWordCount <in_path> <out_path> <local_jar_path>");
      return 3;
    }

    var inputPath = args[0];
    var outputPath = args[1];
    var localJarPath = args[2];

    var tezConf = new TezConfiguration(getConf());

    //        tezConf.set(TezConfiguration.TEZ_FRAMEWORK_MODE, "STANDALONE_ZOOKEEPER");
    //        tezConf.set(TezConfiguration.TEZ_AM_ZOOKEEPER_QUORUM, ZK_ADDRESS);
    //        tezConf.set(TezConfiguration.TEZ_AM_CURATOR_SESSION_TIMEOUT, "30000ms");
    tezConf.setBoolean(TezConfiguration.TEZ_LOCAL_MODE, false);

    var fs = FileSystem.get(tezConf);

    var stagingDir = new Path("/tmp/tez-staging/" + System.currentTimeMillis());
    var remoteJarPath = new Path(stagingDir, "ZkStandaloneWordCount.jar");

    LOG.info("Uploading job JAR to: {}", remoteJarPath);
    fs.copyFromLocalFile(false, true, new Path(localJarPath), remoteJarPath);

    var jarStatus = fs.getFileStatus(remoteJarPath);
    var jobJarResource =
        LocalResource.newInstance(
            URL.fromPath(remoteJarPath),
            LocalResourceType.FILE,
            LocalResourceVisibility.APPLICATION,
            jarStatus.getLen(),
            jarStatus.getModificationTime());

    var localResources = Map.of("ZkStandaloneWordCount.jar", jobJarResource);

    LOG.info("Starting Tez Client with ZK Address: {}", ZK_ADDRESS);

    var tezClient = TezClient.create("ZkWordCount", tezConf, true);

    try {
      tezClient.start();
      LOG.info("Waiting for Tez AM to register");
      tezClient.waitTillReady();
      LOG.info("Tez AM discovered! Submitting DAG...");

      var dag = createDAG(tezConf, inputPath, outputPath, localResources);
      var dagClient = tezClient.submitDAG(dag);

      var dagStatus = dagClient.waitForCompletionWithStatusUpdates(null);

      if (dagStatus.getState() == State.SUCCEEDED) {
        LOG.info("DAG Succeeded");
        return 0;
      } else {
        LOG.error("DAG Failed with state: {}", dagStatus.getState());
        return 1;
      }

    } finally {
      tezClient.stop();
    }
  }

  private DAG createDAG(
      TezConfiguration tezConf,
      String inputPath,
      String outputPath,
      Map<String, LocalResource> localResources) {
    var dataSource =
        MRInput.createConfigBuilder(new Configuration(tezConf), TextInputFormat.class, inputPath)
            .build();

    var dataSink =
        MROutput.createConfigBuilder(new Configuration(tezConf), TextOutputFormat.class, outputPath)
            .build();

    var tokenizerVertex =
        Vertex.create("Tokenizer", ProcessorDescriptor.create(TokenProcessor.class.getName()))
            .addDataSource("Input", dataSource)
            .addTaskLocalFiles(localResources);

    var summerVertex =
        Vertex.create(
                "Summer", ProcessorDescriptor.create(SumProcessor.class.getName()), 1) // 1 Reducer
            .addDataSink("Output", dataSink)
            .addTaskLocalFiles(localResources);

    var edgeConf =
        OrderedPartitionedKVEdgeConfig.newBuilder(
                Text.class.getName(), IntWritable.class.getName(), HashPartitioner.class.getName())
            .setFromConfiguration(tezConf)
            .build();

    return DAG.create("ZkWordCountDAG")
        .addVertex(tokenizerVertex)
        .addVertex(summerVertex)
        .addEdge(Edge.create(tokenizerVertex, summerVertex, edgeConf.createDefaultEdgeProperty()));
  }

  public static class TokenProcessor extends SimpleMRProcessor {
    private static final IntWritable one = new IntWritable(1);
    private final Text word = new Text();

    public TokenProcessor(ProcessorContext context) {
      super(context);
    }

    @Override
    public void run() throws Exception {
      // Get inputs/outputs
      var inputs = getInputs();
      var outputs = getOutputs();

      var reader = (org.apache.tez.mapreduce.lib.MRReader) inputs.get("Input").getReader();
      var writer = (KeyValueWriter) outputs.get("Summer").getWriter();

      while (reader.next()) {
        var val = reader.getCurrentValue();
        var line = val.toString();
        var tokenizer = new StringTokenizer(line);

        while (tokenizer.hasMoreTokens()) {
          word.set(tokenizer.nextToken());
          writer.write(word, one);
        }
      }
    }
  }

  public static class SumProcessor extends SimpleMRProcessor {
    public SumProcessor(ProcessorContext context) {
      super(context);
    }

    @Override
    public void run() throws Exception {
      var inputs = getInputs();
      var outputs = getOutputs();

      var reader = (KeyValuesReader) inputs.get("Tokenizer").getReader();
      var writer = (KeyValueWriter) outputs.get("Output").getWriter();

      while (reader.next()) {
        var key = reader.getCurrentKey();
        var values = reader.getCurrentValues();

        int sum = 0;
        for (var val : values) {
          sum += ((IntWritable) val).get();
        }
        writer.write(key, new IntWritable(sum));
      }
    }
  }
}
