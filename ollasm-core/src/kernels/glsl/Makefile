GLSLC = glslc
GLSLC_FLAGS = -O --target-env=vulkan1.1


SHADERS = dequant_q4_0.spv matmul_q4_0.spv \
          dequant_q4_1.spv dequant_q5_0.spv \
          dequant_q8_0.spv dequant_q4_K.spv \
          dequant_q2_K.spv dequant_q3_K.spv \
          dequant_q5_K.spv dequant_q6_K.spv dequant_q8_K.spv \
          matmul_q4_1.spv matmul_q4_K.spv \
          matmul_q5_0.spv matmul_q8_0.spv \
          fused_matmul_dequant_q4_0.spv \
          warp_matmul_q4_0.spv subgroup_softmax.spv \
          bvh_traverse.spv bvh_software_traverse.spv \
          ray_activation_query.spv bvh_build.spv bvh_attention.spv bvh_backward.spv
TARGETS = $(SHADERS)

all: $(TARGETS)

%.spv: %.comp
	$(GLSLC) $(GLSLC_FLAGS) $< -o $@

clean:
	rm -f $(TARGETS)

.PHONY: all clean
