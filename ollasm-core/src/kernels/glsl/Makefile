GLSLC = glslc
GLSLC_FLAGS = -O

SHADERS = dequant_q4_0.spv matmul_q4_0.spv \
          dequant_q4_1.spv dequant_q5_0.spv \
          dequant_q8_0.spv dequant_q4_K.spv \
          ray_activation_query.spv bvh_build.spv
TARGETS = $(SHADERS)

all: $(TARGETS)

%.spv: %.comp
	$(GLSLC) $(GLSLC_FLAGS) $< -o $@

clean:
	rm -f $(TARGETS)

.PHONY: all clean
