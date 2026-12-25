UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
CXX := clang++
CXXFLAGS := -O2 -std=c++17 -fobjc-arc -Wall -Wextra -Werror -Iinclude
FRAMEWORKS := -framework Foundation
CRYPTO_LIBS :=
RUNTIME_TEST_TARGET = $(BUILD)/test_runtime_contract
RUNTIME_TEST_COMMAND = $(BUILD)/test_runtime_contract
else
GNUSTEP_PREFIX ?= $(HOME)/.local/mil-hwx-gnustep
GNUSTEP_CONFIG ?= $(GNUSTEP_PREFIX)/bin/gnustep-config
ifeq ($(origin CXX),default)
CXX := $(or $(firstword $(wildcard /usr/bin/clang++-18 /usr/bin/clang++-17 /usr/bin/clang++-16 /usr/bin/clang++-15 /usr/bin/clang++-14)),$(shell command -v clang++ 2>/dev/null))
endif
GNUSTEP_FLAGS := $(shell GNUSTEP_CONFIG_FILE=$(GNUSTEP_PREFIX)/etc/GNUstep/GNUstep.conf $(GNUSTEP_CONFIG) --objc-flags 2>/dev/null)
CXXFLAGS := -std=c++17 -fobjc-arc $(GNUSTEP_FLAGS) -Wall -Wextra -Werror -Iinclude
FRAMEWORKS := $(shell GNUSTEP_CONFIG_FILE=$(GNUSTEP_PREFIX)/etc/GNUstep/GNUstep.conf $(GNUSTEP_CONFIG) --base-libs 2>/dev/null)
CRYPTO_LIBS := -lcrypto
RUNTIME_TEST_TARGET =
RUNTIME_TEST_COMMAND = :
endif
BUILD := build

SUPPORT_SOURCES := lib/Support/ANEDiagnostic.mm
MIL_LEXER_SOURCES := lib/MIL/MILLexer.mm
MIL_PARSER_SOURCES := lib/MIL/MILSyntax.mm lib/MIL/MILParser.mm lib/MIL/MILPrinter.mm
GRAPH_SOURCES := lib/IR/ANEGraphIR.mm lib/IR/ANEGraphVerifier.mm lib/MIL/MILGraphImporter.mm
OP_GRAPH_SOURCES := lib/IR/ANEOperationGraph.mm
TRANSFORM_SOURCES := lib/Transform/ANENormalizePass.mm lib/Transform/ANEDecomposePass.mm
FUSION_SOURCES := lib/Transform/ANEFusionPass.mm plugins/H16G/H16GTarget.mm
LEGALIZE_SOURCES := lib/Transform/ANEH16GLegalizePass.mm
SCHEDULED_SOURCES := lib/IR/ANEScheduledGraph.mm lib/Planning/ANETilePlanner.mm lib/Planning/ANEMemoryPlanner.mm lib/Planning/ANEComposedRegionPlanner.mm lib/Planning/ANEProgramPartition.mm lib/Planning/ANETaskScheduler.mm
STRUCTURED_TD_SOURCES := plugins/H16G/Encoding/H16GTDWriter.mm plugins/H16G/Encoding/H16GConvEncoder.mm plugins/H16G/Encoding/H16GConvChainEncoder.mm plugins/H16G/Encoding/H16GDepthwiseEncoder.mm plugins/H16G/Encoding/H16GRegularConvEncoder.mm plugins/H16G/Encoding/H16GMatmulEncoder.mm plugins/H16G/Encoding/H16GALUEncoder.mm plugins/H16G/Encoding/H16GBroadcastALUEncoder.mm plugins/H16G/Encoding/H16GMatrixRowDivisionEncoder.mm plugins/H16G/Encoding/H16GLUTEncoder.mm plugins/H16G/Encoding/H16GReduceEncoder.mm plugins/H16G/Encoding/H16GSRAMChainEncoder.mm plugins/H16G/Encoding/H16GLayoutEncoder.mm plugins/H16G/Encoding/H16GLayoutConvChainEncoder.mm plugins/H16G/Encoding/H16GDecodedFormValidator.mm plugins/H16G/Encoding/H16GMixedTaskEncoder.mm
TASK_ENCODING_SOURCES := plugins/H16G/Encoding/H16GEncodedTask.mm plugins/H16G/Encoding/H16GTaskEncoder.mm plugins/H16G/Encoding/H16GTaskComposer.mm
CONSTANT_PACKER_SOURCES := plugins/H16G/Encoding/H16GConstantPacker.mm
OBJECT_WRITER_SOURCES := lib/HWX/HWXObjectWriter.mm
STAGED_DRIVER_SOURCES := lib/Driver/ANEStagedCompiler.mm plugins/H16G/Encoding/H16GProgramEncoder.mm plugins/H16G/Encoding/H16GProgramAssembler.mm $(TASK_ENCODING_SOURCES)
PASS_SOURCES := lib/Pass/ANEPassManager.mm
PLUGIN_SOURCES := lib/Plugin/ANEPluginRegistry.mm
DRIVER_SOURCES := lib/Model/ANEBlobResolver.mm lib/Runtime/ANEExecutableBundle.mm lib/Driver/ANECompiler.mm
H16_FORMULA_SOURCES := plugins/H16G/Encoding/H16ConvProgram.cpp plugins/H16G/Encoding/H17DenseConv.cpp plugins/H13/H13Program.cpp
PRODUCTION_COMPILER_SOURCES := $(SUPPORT_SOURCES) $(MIL_LEXER_SOURCES) $(MIL_PARSER_SOURCES) $(GRAPH_SOURCES) $(OP_GRAPH_SOURCES) $(TRANSFORM_SOURCES) $(FUSION_SOURCES) $(LEGALIZE_SOURCES) $(SCHEDULED_SOURCES) $(STRUCTURED_TD_SOURCES) $(OBJECT_WRITER_SOURCES) $(CONSTANT_PACKER_SOURCES) $(STAGED_DRIVER_SOURCES) $(H16_FORMULA_SOURCES) lib/Driver/ANECompiler.mm lib/Model/ANEBlobResolver.mm lib/HWX/ANEHWXArtifact.mm lib/HWX/HWXImage.mm lib/Runtime/ANEExecutableBundle.mm
RUNTIME_SOURCES := lib/Runtime/ANEProvisionedRuntime.mm
RUNTIME_BUNDLE_SOURCES := lib/HWX/ANEHWXArtifact.mm lib/HWX/HWXImage.mm lib/IR/ANEGraphIR.mm lib/Runtime/ANEExecutableBundle.mm $(RUNTIME_SOURCES)
RUNTIME_INCLUDES := -Ilib/IR -Ilib/HWX -Ilib/Runtime
BENCHMARK_STATS_SOURCES := lib/Runtime/ANEBenchmarkStats.cpp
H13_SOURCES := plugins/H13/ANEH13Compiler.mm plugins/H13/H13ANEC.cpp
H14_SOURCES := plugins/H14/ANEH14Compiler.mm plugins/H14/H14Program.cpp

.PHONY: all test clean test-cli test-no-pattern-shortcuts

all: test

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/test_diagnostics: tests/test_diagnostics.mm $(SUPPORT_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) $^ $(FRAMEWORKS) -o $@

$(BUILD)/test_benchmark_stats: tests/test_benchmark_stats.cpp lib/Runtime/ANEBenchmarkStats.cpp | $(BUILD)
	$(CXX) $(filter-out -fobjc-exceptions,$(CXXFLAGS)) $^ -o $@

$(BUILD)/test_mil_lexer: tests/test_mil_lexer.mm $(SUPPORT_SOURCES) $(MIL_LEXER_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilib/MIL $^ $(FRAMEWORKS) -o $@

$(BUILD)/test_mil_parser: tests/test_mil_parser.mm $(SUPPORT_SOURCES) $(MIL_LEXER_SOURCES) $(MIL_PARSER_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilib/MIL $^ $(FRAMEWORKS) -o $@

$(BUILD)/test_graph_import: tests/test_graph_import.mm $(SUPPORT_SOURCES) $(MIL_LEXER_SOURCES) $(MIL_PARSER_SOURCES) $(GRAPH_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilib/MIL -Ilib/IR $^ $(FRAMEWORKS) -o $@

$(BUILD)/test_operation_graph: tests/test_operation_graph.mm $(SUPPORT_SOURCES) lib/IR/ANEGraphIR.mm $(OP_GRAPH_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilib/IR $^ $(FRAMEWORKS) -o $@

$(BUILD)/test_graph_transforms: tests/test_graph_transforms.mm $(SUPPORT_SOURCES) lib/IR/ANEGraphIR.mm $(OP_GRAPH_SOURCES) $(TRANSFORM_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilib/IR -Ilib/Transform $^ $(FRAMEWORKS) -o $@

$(BUILD)/test_structural_fusion: tests/test_structural_fusion.mm $(SUPPORT_SOURCES) lib/IR/ANEGraphIR.mm $(OP_GRAPH_SOURCES) $(TRANSFORM_SOURCES) $(FUSION_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilib/IR -Ilib/Transform -Iplugins/H16G $^ $(FRAMEWORKS) -o $@

$(BUILD)/test_h16g_legalization: tests/test_h16g_legalization.mm $(SUPPORT_SOURCES) $(MIL_LEXER_SOURCES) $(MIL_PARSER_SOURCES) $(GRAPH_SOURCES) $(OP_GRAPH_SOURCES) $(TRANSFORM_SOURCES) $(FUSION_SOURCES) $(LEGALIZE_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilib/MIL -Ilib/IR -Ilib/Transform -Iplugins/H16G $^ $(FRAMEWORKS) -o $@

$(BUILD)/test_hwx_planning: tests/test_hwx_planning.mm $(SUPPORT_SOURCES) $(MIL_LEXER_SOURCES) $(MIL_PARSER_SOURCES) $(GRAPH_SOURCES) $(OP_GRAPH_SOURCES) $(TRANSFORM_SOURCES) $(FUSION_SOURCES) $(LEGALIZE_SOURCES) $(SCHEDULED_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilib/MIL -Ilib/IR -Ilib/Transform -Ilib/Planning -Iplugins/H16G $^ $(FRAMEWORKS) -o $@

$(BUILD)/test_structured_td_encoding: tests/test_structured_td_encoding.mm $(SUPPORT_SOURCES) lib/HWX/HWXImage.mm plugins/H16G/H16GTarget.mm $(STRUCTURED_TD_SOURCES) $(TASK_ENCODING_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilib/HWX -Ilib/IR -Iplugins/H16G -Iplugins/H16G/Encoding $^ $(FRAMEWORKS) $(CRYPTO_LIBS) -o $@

$(BUILD)/test_program_partition: tests/test_program_partition.mm lib/Planning/ANEProgramPartition.mm | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilib/Planning $^ $(FRAMEWORKS) -o $@

$(BUILD)/test_program_composition: tests/test_program_composition.mm plugins/H16G/H16GTarget.mm $(STRUCTURED_TD_SOURCES) $(TASK_ENCODING_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilib/IR -Iplugins/H16G -Iplugins/H16G/Encoding $^ $(FRAMEWORKS) $(CRYPTO_LIBS) -o $@

$(BUILD)/test_hwx_object_writer: tests/test_hwx_object_writer.mm lib/HWX/HWXImage.mm $(OBJECT_WRITER_SOURCES) $(STRUCTURED_TD_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilib/HWX -Ilib/IR -Iplugins/H16G/Encoding $^ $(FRAMEWORKS) -o $@

$(BUILD)/test_h16g_constant_packing: tests/test_h16g_constant_packing.mm $(CONSTANT_PACKER_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) -Iplugins/H16G/Encoding $^ $(FRAMEWORKS) $(CRYPTO_LIBS) -o $@

$(BUILD)/test_staged_conv_compiler: tests/test_staged_conv_compiler.mm $(SUPPORT_SOURCES) $(MIL_LEXER_SOURCES) $(MIL_PARSER_SOURCES) $(GRAPH_SOURCES) $(OP_GRAPH_SOURCES) $(TRANSFORM_SOURCES) $(FUSION_SOURCES) $(LEGALIZE_SOURCES) $(SCHEDULED_SOURCES) $(STRUCTURED_TD_SOURCES) $(OBJECT_WRITER_SOURCES) $(CONSTANT_PACKER_SOURCES) $(STAGED_DRIVER_SOURCES) $(H16_FORMULA_SOURCES) lib/Model/ANEBlobResolver.mm lib/HWX/ANEHWXArtifact.mm lib/HWX/HWXImage.mm lib/Runtime/ANEExecutableBundle.mm | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilib/MIL -Ilib/IR -Ilib/Transform -Ilib/Planning -Ilib/Driver -Ilib/Model -Ilib/HWX -Ilib/Runtime -Iplugins/H16G -Iplugins/H16G/Encoding $^ $(FRAMEWORKS) $(CRYPTO_LIBS) -o $@

$(BUILD)/test_pass_manager: tests/test_pass_manager.mm $(SUPPORT_SOURCES) $(PASS_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilib/Pass $^ $(FRAMEWORKS) -o $@

$(BUILD)/test_plugin_registry: tests/test_plugin_registry.mm $(SUPPORT_SOURCES) $(PLUGIN_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilib/Plugin $^ $(FRAMEWORKS) -o $@

$(BUILD)/h13_exec: tests/hardware/run_h13.mm $(RUNTIME_BUNDLE_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(RUNTIME_INCLUDES) $^ $(FRAMEWORKS) -framework IOSurface -ldl -o $@

$(BUILD)/conv_exec: tests/hardware/run_conv_relu.mm $(RUNTIME_BUNDLE_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(RUNTIME_INCLUDES) $^ $(FRAMEWORKS) -framework IOSurface -ldl -o $@

$(BUILD)/layout_exec: tests/hardware/run_layout.mm $(RUNTIME_BUNDLE_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(RUNTIME_INCLUDES) $^ $(FRAMEWORKS) -framework IOSurface -ldl -o $@

$(BUILD)/layout_conv_exec: tests/hardware/run_layout_conv.mm $(RUNTIME_BUNDLE_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(RUNTIME_INCLUDES) $^ $(FRAMEWORKS) -framework IOSurface -ldl -o $@

$(BUILD)/depthwise_exec: tests/hardware/run_depthwise.mm $(RUNTIME_BUNDLE_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(RUNTIME_INCLUDES) $^ $(FRAMEWORKS) -framework IOSurface -ldl -o $@

$(BUILD)/regular_conv_exec: tests/hardware/run_regular_conv.mm $(RUNTIME_BUNDLE_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(RUNTIME_INCLUDES) $^ $(FRAMEWORKS) -framework IOSurface -ldl -o $@

$(BUILD)/matmul_exec: tests/hardware/run_matmul.mm $(RUNTIME_BUNDLE_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(RUNTIME_INCLUDES) $^ $(FRAMEWORKS) -framework IOSurface -ldl -o $@

$(BUILD)/alu_exec: tests/hardware/run_alu.mm $(RUNTIME_BUNDLE_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(RUNTIME_INCLUDES) $^ $(FRAMEWORKS) -framework IOSurface -ldl -o $@

$(BUILD)/unary_exec: tests/hardware/run_unary.mm $(RUNTIME_BUNDLE_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(RUNTIME_INCLUDES) $^ $(FRAMEWORKS) -framework IOSurface -ldl -o $@

$(BUILD)/reduce_exec: tests/hardware/run_reduce.mm $(RUNTIME_BUNDLE_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(RUNTIME_INCLUDES) $^ $(FRAMEWORKS) -framework IOSurface -ldl -o $@

$(BUILD)/broadcast_alu_exec: tests/hardware/run_broadcast_alu.mm $(RUNTIME_BUNDLE_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(RUNTIME_INCLUDES) $^ $(FRAMEWORKS) -framework IOSurface -ldl -o $@

$(BUILD)/online_reduction_exec: tests/hardware/run_online_reduction.mm $(RUNTIME_BUNDLE_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(RUNTIME_INCLUDES) $^ $(FRAMEWORKS) -framework IOSurface -ldl -o $@

$(BUILD)/affine_scan_exec: tests/hardware/run_affine_scan.mm $(RUNTIME_BUNDLE_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(RUNTIME_INCLUDES) $^ $(FRAMEWORKS) -framework IOSurface -ldl -o $@

$(BUILD)/chunked_deltanet_exec: tests/hardware/run_chunked_deltanet.mm tests/hardware/ANEAppleBaselineRuntime.mm $(BENCHMARK_STATS_SOURCES) $(RUNTIME_BUNDLE_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(RUNTIME_INCLUDES) -Itests/hardware $^ $(FRAMEWORKS) -framework IOSurface -ldl -o $@

$(BUILD)/matmul_gelu_exec: tests/hardware/run_matmul_gelu.mm $(RUNTIME_BUNDLE_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(RUNTIME_INCLUDES) $^ $(FRAMEWORKS) -framework IOSurface -ldl -o $@

$(BUILD)/compiler_ab_benchmark: tests/hardware/benchmark_compiler_ab.mm tests/hardware/ANEAppleBaselineRuntime.mm $(BENCHMARK_STATS_SOURCES) $(RUNTIME_BUNDLE_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(RUNTIME_INCLUDES) -Itests/hardware $^ $(FRAMEWORKS) -framework IOSurface -ldl -o $@

$(BUILD)/profile_program_chain: tests/hardware/profile_program_chain.mm $(BENCHMARK_STATS_SOURCES) $(RUNTIME_BUNDLE_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(RUNTIME_INCLUDES) $^ $(FRAMEWORKS) -framework IOSurface -ldl -o $@

$(BUILD)/scalar_fold_exec: tests/hardware/run_scalar_fold.mm $(RUNTIME_BUNDLE_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(RUNTIME_INCLUDES) $^ $(FRAMEWORKS) -framework IOSurface -ldl -o $@

$(BUILD)/prepare_broadcast_alu: tests/hardware/prepare_broadcast_alu.mm lib/HWX/ANEHWXArtifact.mm lib/HWX/HWXImage.mm lib/HWX/HWXObjectWriter.mm lib/IR/ANEGraphIR.mm lib/Runtime/ANEExecutableBundle.mm plugins/H16G/Encoding/H16GTDWriter.mm plugins/H16G/Encoding/H16GConvChainEncoder.mm plugins/H16G/Encoding/H16GBroadcastALUEncoder.mm | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilib/HWX -Ilib/IR -Ilib/Runtime -Iplugins/H16G/Encoding $^ $(FRAMEWORKS) -o $@

$(BUILD)/prepare_layout: tests/hardware/prepare_layout.mm $(PRODUCTION_COMPILER_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilib/MIL -Ilib/IR -Ilib/Transform -Ilib/Planning -Ilib/Driver -Ilib/HWX -Ilib/Model -Ilib/Runtime -Iplugins/H16G -Iplugins/H16G/Encoding $^ $(FRAMEWORKS) -o $@

$(BUILD)/prepare_layout_conv: tests/hardware/prepare_layout_conv.mm $(PRODUCTION_COMPILER_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilib/MIL -Ilib/IR -Ilib/Transform -Ilib/Planning -Ilib/Driver -Ilib/HWX -Ilib/Model -Ilib/Runtime -Iplugins/H16G -Iplugins/H16G/Encoding $^ $(FRAMEWORKS) -o $@

$(BUILD)/prepare_depthwise: tests/hardware/prepare_depthwise.mm $(PRODUCTION_COMPILER_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilib/MIL -Ilib/IR -Ilib/Transform -Ilib/Planning -Ilib/Driver -Ilib/HWX -Ilib/Model -Ilib/Runtime -Iplugins/H16G -Iplugins/H16G/Encoding $^ $(FRAMEWORKS) -o $@

$(BUILD)/prepare_regular_conv: tests/hardware/prepare_regular_conv.mm $(PRODUCTION_COMPILER_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilib/MIL -Ilib/IR -Ilib/Transform -Ilib/Planning -Ilib/Driver -Ilib/HWX -Ilib/Model -Ilib/Runtime -Iplugins/H16G -Iplugins/H16G/Encoding $^ $(FRAMEWORKS) -o $@

$(BUILD)/prepare_matmul: tests/hardware/prepare_matmul.mm $(PRODUCTION_COMPILER_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilib/MIL -Ilib/IR -Ilib/Transform -Ilib/Planning -Ilib/Driver -Ilib/HWX -Ilib/Model -Ilib/Runtime -Iplugins/H16G -Iplugins/H16G/Encoding $^ $(FRAMEWORKS) -o $@

$(BUILD)/prepare_alu: tests/hardware/prepare_alu.mm $(PRODUCTION_COMPILER_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilib/MIL -Ilib/IR -Ilib/Transform -Ilib/Planning -Ilib/Driver -Ilib/HWX -Ilib/Model -Ilib/Runtime -Iplugins/H16G -Iplugins/H16G/Encoding $^ $(FRAMEWORKS) -o $@

$(BUILD)/prepare_unary: tests/hardware/prepare_unary.mm $(PRODUCTION_COMPILER_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilib/MIL -Ilib/IR -Ilib/Transform -Ilib/Planning -Ilib/Driver -Ilib/HWX -Ilib/Model -Ilib/Runtime -Iplugins/H16G -Iplugins/H16G/Encoding $^ $(FRAMEWORKS) -o $@

$(BUILD)/prepare_reduce: tests/hardware/prepare_reduce.mm $(PRODUCTION_COMPILER_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilib/MIL -Ilib/IR -Ilib/Transform -Ilib/Planning -Ilib/Driver -Ilib/HWX -Ilib/Model -Ilib/Runtime -Iplugins/H16G -Iplugins/H16G/Encoding $^ $(FRAMEWORKS) -o $@

$(BUILD)/attention_exec: tests/hardware/run_attention.mm $(RUNTIME_BUNDLE_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(RUNTIME_INCLUDES) $^ $(FRAMEWORKS) -framework IOSurface -ldl -o $@

$(BUILD)/w8a8_exec: tests/hardware/run_w8a8.mm $(RUNTIME_BUNDLE_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(RUNTIME_INCLUDES) $^ $(FRAMEWORKS) -framework IOSurface -ldl -o $@

$(BUILD)/prepare_w8a8_model: tests/hardware/prepare_w8a8_model.mm | $(BUILD)
	$(CXX) $(CXXFLAGS) $^ $(FRAMEWORKS) -o $@

$(BUILD)/prepare_clean_conv: tests/hardware/prepare_clean_conv.mm lib/HWX/ANEHWXArtifact.mm lib/Runtime/ANEExecutableBundle.mm lib/HWX/HWXImage.mm $(OBJECT_WRITER_SOURCES) $(STRUCTURED_TD_SOURCES) $(CONSTANT_PACKER_SOURCES) lib/IR/ANEGraphIR.mm | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilib/HWX -Ilib/IR -Ilib/Runtime -Iplugins/H16G/Encoding $^ $(FRAMEWORKS) -o $@

$(BUILD)/prepare_staged_conv: tests/hardware/prepare_staged_conv.mm $(SUPPORT_SOURCES) $(MIL_LEXER_SOURCES) $(MIL_PARSER_SOURCES) $(GRAPH_SOURCES) $(OP_GRAPH_SOURCES) $(TRANSFORM_SOURCES) $(FUSION_SOURCES) $(LEGALIZE_SOURCES) $(SCHEDULED_SOURCES) $(STRUCTURED_TD_SOURCES) $(OBJECT_WRITER_SOURCES) $(CONSTANT_PACKER_SOURCES) $(STAGED_DRIVER_SOURCES) $(H16_FORMULA_SOURCES) lib/Model/ANEBlobResolver.mm lib/HWX/ANEHWXArtifact.mm lib/HWX/HWXImage.mm lib/Runtime/ANEExecutableBundle.mm | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilib/MIL -Ilib/IR -Ilib/Transform -Ilib/Planning -Ilib/Driver -Ilib/Model -Ilib/HWX -Ilib/Runtime -Iplugins/H16G -Iplugins/H16G/Encoding $^ $(FRAMEWORKS) -o $@

$(BUILD)/prepare_staged_w8a8: tests/hardware/prepare_staged_w8a8.mm $(SUPPORT_SOURCES) $(MIL_LEXER_SOURCES) $(MIL_PARSER_SOURCES) $(GRAPH_SOURCES) $(OP_GRAPH_SOURCES) $(TRANSFORM_SOURCES) $(FUSION_SOURCES) $(LEGALIZE_SOURCES) $(SCHEDULED_SOURCES) $(STRUCTURED_TD_SOURCES) $(OBJECT_WRITER_SOURCES) $(CONSTANT_PACKER_SOURCES) $(STAGED_DRIVER_SOURCES) $(H16_FORMULA_SOURCES) lib/Model/ANEBlobResolver.mm lib/HWX/ANEHWXArtifact.mm lib/HWX/HWXImage.mm lib/Runtime/ANEExecutableBundle.mm | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilib/MIL -Ilib/IR -Ilib/Transform -Ilib/Planning -Ilib/Driver -Ilib/Model -Ilib/HWX -Ilib/Runtime -Iplugins/H16G -Iplugins/H16G/Encoding $^ $(FRAMEWORKS) -o $@

$(BUILD)/prepare_staged_attention: tests/hardware/prepare_staged_attention.mm $(SUPPORT_SOURCES) $(MIL_LEXER_SOURCES) $(MIL_PARSER_SOURCES) $(GRAPH_SOURCES) $(OP_GRAPH_SOURCES) $(TRANSFORM_SOURCES) $(FUSION_SOURCES) $(LEGALIZE_SOURCES) $(SCHEDULED_SOURCES) $(STRUCTURED_TD_SOURCES) $(OBJECT_WRITER_SOURCES) $(CONSTANT_PACKER_SOURCES) $(STAGED_DRIVER_SOURCES) $(H16_FORMULA_SOURCES) lib/Model/ANEBlobResolver.mm lib/HWX/ANEHWXArtifact.mm lib/HWX/HWXImage.mm lib/Runtime/ANEExecutableBundle.mm | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilib/MIL -Ilib/IR -Ilib/Transform -Ilib/Planning -Ilib/Driver -Ilib/Model -Ilib/HWX -Ilib/Runtime -Iplugins/H16G -Iplugins/H16G/Encoding $^ $(FRAMEWORKS) -o $@

$(BUILD)/test_compiler_e2e: tests/test_compiler_e2e.mm $(PRODUCTION_COMPILER_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilib/MIL -Ilib/IR -Ilib/Transform -Ilib/Planning -Ilib/Driver -Ilib/HWX -Ilib/Model -Ilib/Runtime -Iplugins/H16G -Iplugins/H16G/Encoding $^ $(FRAMEWORKS) $(CRYPTO_LIBS) -o $@

$(BUILD)/mil-hwxc: tools/mil-hwxc.mm lib/Driver/ANESpatialCompiler.mm lib/Driver/ANESpatialCompiler.h $(PRODUCTION_COMPILER_SOURCES) $(H13_SOURCES) $(H14_SOURCES) plugins/H13/ANEH13Compiler.h plugins/H13/H13Program.h $(wildcard plugins/H13/*.inc) plugins/H14/ANEH14Compiler.h plugins/H14/H14Program.h $(wildcard plugins/H14/*.inc) $(wildcard plugins/H17/*.inc) $(wildcard plugins/H18/*.inc) | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilib/MIL -Ilib/IR -Ilib/Transform -Ilib/Planning -Ilib/Driver -Ilib/HWX -Ilib/Model -Ilib/Runtime -Iplugins/H16G -Iplugins/H16G/Encoding -Iplugins/H13 -Iplugins/H14 -Iplugins/H17 -Iplugins/H18 $(filter %.mm %.cpp,$^) $(FRAMEWORKS) -o $@

# Qualification-only compiler for building the isolated transformer-r2 kit.
# Production admits the qualified attention chain. The candidate compiler
# opens only the still-unproved standalone layer-normalization gate.
$(BUILD)/mil-hwxc-transformer-r2-candidate: tools/mil-hwxc.mm lib/Driver/ANESpatialCompiler.mm lib/Driver/ANESpatialCompiler.h $(PRODUCTION_COMPILER_SOURCES) $(H13_SOURCES) $(H14_SOURCES) plugins/H13/ANEH13Compiler.h plugins/H13/H13Program.h $(wildcard plugins/H13/*.inc) plugins/H14/ANEH14Compiler.h plugins/H14/H14Program.h $(wildcard plugins/H14/*.inc) $(wildcard plugins/H17/*.inc) $(wildcard plugins/H18/*.inc) | $(BUILD)
	$(CXX) $(CXXFLAGS) -DH16G_ENABLE_UNQUALIFIED_TRANSFORMER_R2=1 -Ilib/MIL -Ilib/IR -Ilib/Transform -Ilib/Planning -Ilib/Driver -Ilib/HWX -Ilib/Model -Ilib/Runtime -Iplugins/H16G -Iplugins/H16G/Encoding -Iplugins/H13 -Iplugins/H14 -Iplugins/H17 -Iplugins/H18 $(filter %.mm %.cpp,$^) $(FRAMEWORKS) -o $@

test-cli: $(BUILD)/mil-hwxc
	bash tests/test_cli.sh

test-no-pattern-shortcuts: $(BUILD)/mil-hwxc
	bash tests/test_no_pattern_shortcuts.sh

$(BUILD)/test_runtime_contract: tests/test_runtime_contract.mm lib/HWX/ANEHWXArtifact.mm lib/HWX/HWXImage.mm lib/IR/ANEGraphIR.mm lib/Runtime/ANEExecutableBundle.mm $(RUNTIME_SOURCES) | $(BUILD)
	$(CXX) $(CXXFLAGS) -Ilib/IR -Ilib/HWX -Ilib/Runtime $^ $(FRAMEWORKS) -framework IOSurface -ldl -o $@

test: $(BUILD)/test_diagnostics $(BUILD)/test_benchmark_stats $(BUILD)/test_mil_lexer $(BUILD)/test_mil_parser $(BUILD)/test_graph_import $(BUILD)/test_operation_graph $(BUILD)/test_graph_transforms $(BUILD)/test_structural_fusion $(BUILD)/test_h16g_legalization $(BUILD)/test_hwx_planning $(BUILD)/test_structured_td_encoding $(BUILD)/test_program_partition $(BUILD)/test_program_composition $(BUILD)/test_hwx_object_writer $(BUILD)/test_h16g_constant_packing $(BUILD)/test_staged_conv_compiler $(BUILD)/test_pass_manager $(BUILD)/test_plugin_registry $(BUILD)/test_compiler_e2e $(RUNTIME_TEST_TARGET) test-cli test-no-pattern-shortcuts
	$(BUILD)/test_diagnostics
	$(BUILD)/test_benchmark_stats
	$(BUILD)/test_mil_lexer
	$(BUILD)/test_mil_parser
	$(BUILD)/test_graph_import
	$(BUILD)/test_operation_graph
	$(BUILD)/test_graph_transforms
	$(BUILD)/test_structural_fusion
	$(BUILD)/test_h16g_legalization
	$(BUILD)/test_hwx_planning
	$(BUILD)/test_structured_td_encoding
	$(BUILD)/test_program_partition
	$(BUILD)/test_program_composition
	$(BUILD)/test_hwx_object_writer
	$(BUILD)/test_h16g_constant_packing
	$(BUILD)/test_staged_conv_compiler
	$(BUILD)/test_pass_manager
	$(BUILD)/test_plugin_registry
	$(BUILD)/test_compiler_e2e
	$(RUNTIME_TEST_COMMAND)
	bash tests/test_release_hygiene.sh

.PHONY: test-h13
test-h13: $(BUILD)/test_h13_encoding $(BUILD)/test_h13_linked_ring $(BUILD)/test_h13_anec $(BUILD)/mil-hwxc
	$(BUILD)/test_h13_encoding
	$(BUILD)/test_h13_linked_ring
	$(BUILD)/test_h13_anec
	python3 tests/test_h13_cli.py $(BUILD)/mil-hwxc
	python3 tests/test_h13_split_cli.py $(BUILD)/mil-hwxc
	python3 tests/test_h13_layout_cli.py $(BUILD)/mil-hwxc
	python3 tests/test_h13_composite_cli.py $(BUILD)/mil-hwxc
	python3 tests/test_h13_batched_cli.py $(BUILD)/mil-hwxc
	python3 tests/test_h13_registry_cli.py $(BUILD)/mil-hwxc
	python3 tests/test_h13_boolean_cli.py $(BUILD)/mil-hwxc
	python3 tests/test_h13_tile_cli.py $(BUILD)/mil-hwxc
	python3 tests/test_h13_linear_tiling_cli.py $(BUILD)/mil-hwxc
	python3 tests/test_h13_matmul_envelope_cli.py $(BUILD)/mil-hwxc
	python3 tests/test_h13_silu_envelope_cli.py $(BUILD)/mil-hwxc
	python3 tests/test_h13_norm_envelope_cli.py $(BUILD)/mil-hwxc
	python3 tests/test_h13_conv_envelope_cli.py $(BUILD)/mil-hwxc
	python3 tests/test_h13_generic_conv_cli.py $(BUILD)/mil-hwxc
	python3 tests/test_conv_clip_fusion.py $(BUILD)/mil-hwxc
	python3 tests/test_h13_linked_cli.py $(BUILD)/mil-hwxc
	python3 research/h13_l2_edge_parity.py $(BUILD)/mil-hwxc research/oracles/h13-l2-edges/*.json
	python3 research/h13_mobilenet_ring_parity.py $(BUILD)/mil-hwxc
	python3 tests/test_h13_linked_ring_relu6.py $(BUILD)/mil-hwxc
	python3 tests/test_h13_ring_kit_bind.py $(BUILD)/mil-hwxc
	python3 tests/test_h13_select_envelope_cli.py $(BUILD)/mil-hwxc
	python3 tests/test_h13_chain_envelope_cli.py $(BUILD)/mil-hwxc
	python3 tests/test_h13_transpose_cli.py $(BUILD)/mil-hwxc
	python3 tests/test_h13_slice_cli.py $(BUILD)/mil-hwxc
	python3 research/mint_conv_probes.py --check

$(BUILD)/test_h13_linked_ring: tests/test_h13_linked_ring.cpp plugins/H13/H13Program.cpp plugins/H13/H13Program.h $(wildcard plugins/H13/*.inc) | $(BUILD)
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror plugins/H13/H13Program.cpp $< -o $@
.PHONY: test-h13-reference
test-h13-reference: $(BUILD)/mil-hwxc
	python3 tests/test_h13_reference.py $(BUILD)/mil-hwxc
	python3 tests/test_h13_deadline.py
.PHONY: test-h13-simulation
test-h13-simulation: $(BUILD)/mil-hwxc
	python3 tests/test_h13_package_simulation.py
.PHONY: test-h13-parity
test-h13-parity: $(BUILD)/mil-hwxc
	python3 tests/test_h13_parity.py $(BUILD)/mil-hwxc
	python3 tests/test_h13_fixture_programs.py $(BUILD)/mil-hwxc
	python3 tests/test_h13_matvec_programs.py $(BUILD)/mil-hwxc
	python3 tests/test_libane_overrun.py $(BUILD)/mil-hwxc
.PHONY: test-h14-parity
test-h14-parity: $(BUILD)/mil-hwxc
	python3 research/generate_h14_templates.py --check
	python3 tests/test_h14_parity.py $(BUILD)/mil-hwxc
	python3 tests/test_h14_linked_reuse_oracles.py
	python3 tests/test_h14_fixture_programs.py $(BUILD)/mil-hwxc
	python3 tests/test_h14_matvec_programs.py $(BUILD)/mil-hwxc
	python3 tests/test_h14_matvec_row_programs.py $(BUILD)/mil-hwxc
	python3 tests/test_h14_unary_programs.py $(BUILD)/mil-hwxc
	python3 tests/test_exp_scaled_chain_case.py
	python3 tests/test_h14_exp_chain_cli.py $(BUILD)/mil-hwxc

.PHONY: test-h14-exp-model
test-h14-exp-model:
	python3 tests/test_h14_exp_arithmetic.py

.PHONY: test-h17-parity test-h18-parity
test-h17-parity: $(BUILD)/mil-hwxc
	python3 research/generate_h14_templates.py --check
	python3 tests/test_h17_parity.py $(BUILD)/mil-hwxc H17

test-h18-parity: $(BUILD)/mil-hwxc
	python3 research/generate_h14_templates.py --check
	python3 tests/test_h17_parity.py $(BUILD)/mil-hwxc H18

$(BUILD)/test_h13_encoding: plugins/H13/H13Program.cpp tests/test_h13_encoding.cpp plugins/H13/H13Program.h | $(BUILD)
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror $(filter %.cpp,$^) -o $@

$(BUILD)/test_h13_anec: plugins/H13/H13ANEC.cpp tests/test_h13_anec.cpp plugins/H13/H13Program.h | $(BUILD)
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror $(filter %.cpp,$^) -o $@

.PHONY: test-hwx-inspection
test-hwx-inspection:
	python3 tests/test_hwx_inspection.py

.PHONY: test-h16g-validation
test-h16g-validation: $(BUILD)/prepare_alu
	python3 tests/test_h16g_validation.py
	python3 tests/test_h16g_task_padding.py
	python3 tests/test_h16g_owner.py $(BUILD)/prepare_alu

.PHONY: test-spatial-reference
test-spatial-reference:
	python3 tests/test_spatial_reference.py

.PHONY: test-spatial-compiler test-spatial-mobilenet
# The numerical interpreter needs NumPy; these targets never open a device.
test-spatial-compiler: $(BUILD)/mil-hwxc
	python3 tests/test_spatial_compiler.py $(BUILD)/mil-hwxc

test-spatial-mobilenet: $(BUILD)/mil-hwxc
	python3 tests/test_spatial_compiler.py $(BUILD)/mil-hwxc --acceptance-only

test: test-h13 test-h13-parity test-h13-reference test-h13-simulation test-h14-parity test-h17-parity test-h18-parity test-hwx-inspection test-h16g-validation test-spatial-reference

.PHONY: test-h13-hardware
test-h13-hardware: $(BUILD)/mil-hwxc $(BUILD)/h13_exec
	@test -n "$(H13_MIL)" -a -n "$(H13_MODEL_ROOT)" -a -n "$(H13_INPUTS)" || \
		(echo 'usage: make test-h13-hardware H13_MIL=model.mil H13_MODEL_ROOT=models H13_INPUTS="x=input.fp16"' >&2; exit 64)
	tests/run_h13_hardware.sh "$(H13_MIL)" "$(H13_MODEL_ROOT)" $(H13_INPUTS)

clean:
	rm -rf $(BUILD)

$(BUILD)/test_h14_conv_encoding: tests/test_h14_conv_encoding.cpp plugins/H14/H14Program.cpp plugins/H14/H14Program.h $(wildcard plugins/H14/*.inc) | $(BUILD)
	$(CXX) -std=c++17 -O2 -Wall -Wextra -Werror -Iplugins/H14 -Iplugins/H13 -Iplugins/H17 -Iplugins/H18 tests/test_h14_conv_encoding.cpp plugins/H14/H14Program.cpp -o $@

.PHONY: test-h14-conv
test-h14-conv: $(BUILD)/test_h14_conv_encoding $(BUILD)/mil-hwxc
	$(BUILD)/test_h14_conv_encoding
	python3 tests/test_h14_conv_cli.py $(BUILD)/mil-hwxc
	python3 tests/test_h14_linked_ring.py $(BUILD)/mil-hwxc
	python3 tests/test_h14_ring_kit_bind.py $(BUILD)/mil-hwxc

# Every H14 parity run also exercises the formula encoder and linked emitter.
test-h14-parity: test-h14-conv

$(BUILD)/h14_conv_probe: tests/h14_conv_probe.cpp plugins/H14/H14Program.cpp plugins/H14/H14Program.h $(wildcard plugins/H14/*.inc) | $(BUILD)
	$(CXX) -std=c++17 -O2 -Wall -Wextra -Werror -Iplugins/H14 -Iplugins/H13 -Iplugins/H17 -Iplugins/H18 tests/h14_conv_probe.cpp plugins/H14/H14Program.cpp -o $@

.PHONY: test-h14-conv-portable
test-h14-conv-portable: $(BUILD)/h14_conv_probe $(BUILD)/test_h14_conv_encoding
	$(BUILD)/test_h14_conv_encoding
	python3 tests/test_h14_conv_cli.py $(BUILD)/h14_conv_probe --probe

H16_CONV_SOURCES := $(H16_FORMULA_SOURCES)
H16_CONV_OBJECTS := $(BUILD)/h16_conv_formula.o $(BUILD)/h17_dense_conv.o $(BUILD)/h16_conv_support.o
$(BUILD)/h16_conv_formula.o: $(H16_CONV_SOURCES) plugins/H16G/Encoding/H16ConvProgram.h plugins/H16G/Encoding/H17DenseConv.h plugins/H16G/Encoding/H16ResNet50Facts.inc plugins/H13/H13Program.h | $(BUILD)
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror -c $< -o $@
$(BUILD)/h17_dense_conv.o: plugins/H16G/Encoding/H17DenseConv.cpp plugins/H16G/Encoding/H17DenseConv.h plugins/H16G/Encoding/H16ConvProgram.h plugins/H13/H13Program.h | $(BUILD)
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror -c $< -o $@
$(BUILD)/h16_conv_support.o: plugins/H13/H13Program.cpp plugins/H13/H13Program.h $(wildcard plugins/H13/*.inc) | $(BUILD)
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror -c $< -o $@
$(BUILD)/h16_conv_dump: tests/h16_conv_dump.cpp $(H16_CONV_OBJECTS) | $(BUILD)
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror $^ -o $@
$(BUILD)/h16_transformer_linear_dump: tests/h16_transformer_linear_dump.cpp $(H16_CONV_OBJECTS) | $(BUILD)
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror $^ -o $@
$(BUILD)/h16_whisper_stem_dump: tests/h16_whisper_stem_dump.cpp $(H16_CONV_OBJECTS) | $(BUILD)
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror $^ -o $@
$(BUILD)/h16_transformer_attention_dump: tests/h16_transformer_attention_dump.cpp $(H16_CONV_OBJECTS) | $(BUILD)
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror $^ -o $@
$(BUILD)/test_h16g_resnet50_packing: tests/test_h16g_resnet50_packing.cpp $(H16_CONV_OBJECTS) | $(BUILD)
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror $^ -o $@
$(BUILD)/test_h16g_resnet50_program: tests/test_h16g_resnet50_program.cpp $(H16_CONV_OBJECTS) | $(BUILD)
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror $^ -o $@
$(BUILD)/h16_transformer_layer_norm_dump: tests/h16_transformer_layer_norm_dump.cpp $(H16_CONV_OBJECTS) | $(BUILD)
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror $^ -o $@

.PHONY: test-h16g test-h17 test-h16g-conv-parity test-h17-conv-parity
test-h16g: test-h16g-conv-parity $(BUILD)/test_h16g_resnet50_packing $(BUILD)/test_h16g_resnet50_program $(BUILD)/mil-hwxc $(BUILD)/mil-hwxc-transformer-r2-candidate $(BUILD)/h16_transformer_linear_dump $(BUILD)/h16_whisper_stem_dump $(BUILD)/h16_transformer_attention_dump $(BUILD)/h16_transformer_layer_norm_dump
	$(BUILD)/test_h16g_resnet50_packing
	$(BUILD)/test_h16g_resnet50_program
	python3 tests/test_h16_h17_conv_cli.py $(BUILD)/mil-hwxc H16G
	python3 tests/test_h16g_denoise_grid_parity.py $(BUILD)/mil-hwxc
	python3 tests/test_h16g_mobilenet_l2.py $(BUILD)/h16_conv_dump
	python3 tests/test_h16g_elementwise_view_cli.py $(BUILD)/mil-hwxc tools/h16g_validate.py
	python3 tests/test_h16g_transformer_linear_parity.py $(BUILD)/h16_transformer_linear_dump
	python3 tests/test_h16g_transformer_linear_cli.py $(BUILD)/mil-hwxc $(BUILD)/h16_transformer_linear_dump
	python3 tests/test_h16g_whisper_stem_cli.py $(BUILD)/mil-hwxc $(BUILD)/h16_whisper_stem_dump
	python3 tests/test_h16g_whisper_stem2_parity.py $(BUILD)/h16_whisper_stem_dump
	python3 tests/test_h16g_transformer_attention_parity.py $(BUILD)/h16_transformer_attention_dump
	python3 tests/test_h16g_transformer_attention_cli.py $(BUILD)/mil-hwxc tools/h16g_validate.py $(BUILD)/mil-hwxc-transformer-r2-candidate
	python3 tests/test_h16g_transformer_layer_norm_parity.py $(BUILD)/h16_transformer_layer_norm_dump
	python3 tests/test_h16g_transformer_layer_norm_cli.py $(BUILD)/mil-hwxc tools/h16g_validate.py $(BUILD)/mil-hwxc-transformer-r2-candidate
.PHONY: test-h16g-attention-reference
# NumPy is optional for the compiler; the ANE2 kit venv runs this numerical test.
test-h16g-attention-reference:
	python3 tests/test_h16g_attention_refs.py
	python3 tests/test_h16g_attention_stage_check.py
test-h17: test-h17-conv-parity $(BUILD)/mil-hwxc
	python3 tests/test_h16_h17_conv_cli.py $(BUILD)/mil-hwxc H17
	python3 tests/test_h17_conv_binary_point_cli.py $(BUILD)/mil-hwxc
	python3 tests/test_h17_dense_conv_cli.py $(BUILD)/mil-hwxc
test-h16g-conv-parity: $(BUILD)/h16_conv_dump
	python3 tests/test_h16_h17_conv_parity.py $< H16G
test-h17-conv-parity: $(BUILD)/h16_conv_dump
	python3 tests/test_h16_h17_conv_parity.py $< H17

test: test-h16g test-h17
