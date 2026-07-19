#define _POSIX_C_SOURCE 200809L
#define _GNU_SOURCE

#include "qicf-vk.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <vulkan/vulkan.h>

struct qicf_vk_shader {
    VkShaderModule module;
    enum qicf_vk_shader_stage stage;
    char          *path;
    bool           valid;
};

struct qicf_vk_pipeline {
    VkPipeline        pipeline;
    VkPipelineLayout  layout;
    VkDescriptorSetLayout desc_layout;
    VkDescriptorPool  desc_pool;
    VkDescriptorSet   desc_set;
    bool              valid;
};

struct qicf_vk_context {
    VkInstance               instance;
    VkPhysicalDevice         phys_dev;
    VkDevice                 device;
    VkQueue                  queue;
    uint32_t                 queue_family;
    VkCommandPool            cmd_pool;
    VkCommandBuffer          cmd_buf;
    VkFence                  fence;

    bool                     has_ray_query;
    bool                     has_float16;

    struct qicf_vk_shader    shaders[QICF_VK_MAX_SHADERS];
    uint32_t                 num_shaders;
    struct qicf_vk_buffer    buffers[QICF_VK_MAX_BUFFERS];
    uint32_t                 num_buffers;

    struct qicf_vk_pipeline  bvh_pipeline;
    struct qicf_vk_pipeline  ray_pipeline;
    struct qicf_vk_pipeline  software_ray_pipeline;
    struct qicf_vk_pipeline  dequant_pipeline;
    struct qicf_vk_pipeline  matmul_pipeline;
    struct qicf_vk_pipeline  attention_pipeline;
    struct qicf_vk_pipeline  backward_pipeline;

    uint64_t                 bvh_node_count;
};

static VkInstance create_instance(void) {
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "ollasm-core",
        .applicationVersion = VK_MAKE_VERSION(1, 0, 0),
        .pEngineName = "ollasm",
        .engineVersion = VK_MAKE_VERSION(1, 0, 0),
        .apiVersion = VK_API_VERSION_1_3,
    };

    const char *extensions[] = {
        VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME,
    };

    const char *layers[] = {
        "VK_LAYER_KHRONOS_validation"
    };

    uint32_t layer_count = 1;

    VkInstanceCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
        .enabledExtensionCount = 1,
        .ppEnabledExtensionNames = extensions,
        .enabledLayerCount = layer_count,
        .ppEnabledLayerNames = layer_count ? layers : NULL,
    };

    VkInstance inst;
    VkResult res = vkCreateInstance(&ci, NULL, &inst);
    if (res == VK_ERROR_LAYER_NOT_PRESENT) {
        ci.enabledLayerCount = 0;
        ci.ppEnabledLayerNames = NULL;
        res = vkCreateInstance(&ci, NULL, &inst);
    }
    if (res != VK_SUCCESS) return NULL;
    return inst;
}

static VkPhysicalDevice pick_physical_device(VkInstance instance, bool *out_ray_query, bool *out_float16) {
    uint32_t count = 0;
    vkEnumeratePhysicalDevices(instance, &count, NULL);
    if (count == 0) return NULL;

    VkPhysicalDevice *devices = malloc(count * sizeof(VkPhysicalDevice));
    vkEnumeratePhysicalDevices(instance, &count, devices);

    VkPhysicalDevice selected = NULL;
    int best_score = -1;

    for (uint32_t i = 0; i < count; i++) {
        VkPhysicalDeviceProperties props;
        vkGetPhysicalDeviceProperties(devices[i], &props);

        uint32_t ext_count = 0;
        vkEnumerateDeviceExtensionProperties(devices[i], NULL, &ext_count, NULL);
        VkExtensionProperties *exts = malloc(ext_count * sizeof(VkExtensionProperties));
        vkEnumerateDeviceExtensionProperties(devices[i], NULL, &ext_count, exts);

        bool has_ray_query = false;
        bool has_float16 = false;
        for (uint32_t j = 0; j < ext_count; j++) {
            if (strcmp(exts[j].extensionName, VK_KHR_RAY_QUERY_EXTENSION_NAME) == 0)
                has_ray_query = true;
            if (strcmp(exts[j].extensionName, VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME) == 0)
                has_float16 = true;
        }
        free(exts);

        int score = 0;
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) score += 100;
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) score += 50;
        if (has_ray_query) score += 30;
        if (has_float16) score += 10;

        if (score > best_score) {
            best_score = score;
            selected = devices[i];
            if (out_ray_query) *out_ray_query = has_ray_query;
            if (out_float16) *out_float16 = has_float16;
        }
    }

    free(devices);
    return selected;
}

static VkDevice create_device(VkPhysicalDevice phys_dev, uint32_t *out_queue_family, bool has_ray_query, bool has_float16) {
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys_dev, &count, NULL);
    VkQueueFamilyProperties *qfams = malloc(count * sizeof(VkQueueFamilyProperties));
    vkGetPhysicalDeviceQueueFamilyProperties(phys_dev, &count, qfams);

    uint32_t qfi = VK_QUEUE_FAMILY_IGNORED;
    for (uint32_t i = 0; i < count; i++) {
        if (qfams[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            qfi = i;
            break;
        }
    }
    free(qfams);

    if (qfi == VK_QUEUE_FAMILY_IGNORED) return NULL;
    if (out_queue_family) *out_queue_family = qfi;

    float priority = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = qfi,
        .queueCount = 1,
        .pQueuePriorities = &priority,
    };

    const char *exts[10];
    uint32_t num_exts = 0;
    if (has_ray_query) {
        exts[num_exts++] = VK_KHR_RAY_QUERY_EXTENSION_NAME;
        exts[num_exts++] = VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME;
        exts[num_exts++] = VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME;
    }
    if (has_float16) {
        exts[num_exts++] = VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME;
        exts[num_exts++] = VK_KHR_16BIT_STORAGE_EXTENSION_NAME;
    }

    void *next_ptr = NULL;

    VkPhysicalDeviceRayQueryFeaturesKHR ray_features = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
        .rayQuery = VK_TRUE,
        .pNext = next_ptr,
    };
    if (has_ray_query) {
        next_ptr = &ray_features;
    }

    VkPhysicalDeviceAccelerationStructureFeaturesKHR as_features = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
        .accelerationStructure = VK_TRUE,
        .pNext = next_ptr,
    };
    if (has_ray_query) {
        next_ptr = &as_features;
    }

    VkPhysicalDeviceShaderFloat16Int8Features float16_features = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
        .shaderFloat16 = VK_TRUE,
        .pNext = next_ptr,
    };
    if (has_float16) {
        next_ptr = &float16_features;
    }

    VkPhysicalDevice16BitStorageFeatures storage16_features = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
        .storageBuffer16BitAccess = VK_TRUE,
        .pNext = next_ptr,
    };
    if (has_float16) {
        next_ptr = &storage16_features;
    }

    VkPhysicalDeviceFeatures2 feats2 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        .pNext = next_ptr,
        .features = {
            .shaderInt64 = VK_TRUE,
            .shaderFloat64 = VK_TRUE,
        },
    };

    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &feats2,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = num_exts,
        .ppEnabledExtensionNames = exts,
    };

    VkDevice dev;
    VkResult res = vkCreateDevice(phys_dev, &dci, NULL, &dev);
    if (res != VK_SUCCESS) return NULL;
    return dev;
}

static VkShaderModule load_spirv(VkDevice dev, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;

    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);

    if (size <= 0 || (size % 4) != 0) { fclose(f); return NULL; }

    uint32_t *code = malloc(size);
    if (!code) { fclose(f); return NULL; }
    if (fread(code, 1, size, f) != (size_t)size) {
        free(code); fclose(f); return NULL;
    }
    fclose(f);

    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = size,
        .pCode = code,
    };

    VkShaderModule module;
    VkResult res = vkCreateShaderModule(dev, &smci, NULL, &module);
    free(code);
    return (res == VK_SUCCESS) ? module : NULL;
}

static int qicf_vk_alloc_buffer_slot(struct qicf_vk_context *ctx) {
    for (uint32_t i = 0; i < QICF_VK_MAX_BUFFERS; i++) {
        if (!ctx->buffers[i].valid) return i;
    }
    return -1;
}

static bool qicf_vk_create_buffer(struct qicf_vk_context *ctx, size_t size,
                                   VkBufferUsageFlags usage,
                                   VkMemoryPropertyFlags props,
                                   struct qicf_vk_buffer *out) {
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };

    if (vkCreateBuffer(ctx->device, &bci, NULL, &out->buf) != VK_SUCCESS)
        return false;

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(ctx->device, out->buf, &req);

    VkPhysicalDeviceMemoryProperties mem_props;
    vkGetPhysicalDeviceMemoryProperties(ctx->phys_dev, &mem_props);

    uint32_t mem_type = VK_MAX_MEMORY_TYPES;
    for (uint32_t i = 0; i < mem_props.memoryTypeCount; i++) {
        if ((req.memoryTypeBits & (1 << i)) &&
            (mem_props.memoryTypes[i].propertyFlags & props) == props) {
            mem_type = i;
            break;
        }
    }
    if (mem_type == VK_MAX_MEMORY_TYPES) {
        vkDestroyBuffer(ctx->device, out->buf, NULL);
        return false;
    }

    VkMemoryAllocateInfo alloc = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = mem_type,
    };

    if (vkAllocateMemory(ctx->device, &alloc, NULL, &out->mem) != VK_SUCCESS) {
        vkDestroyBuffer(ctx->device, out->buf, NULL);
        return false;
    }

    vkBindBufferMemory(ctx->device, out->buf, out->mem, 0);
    out->size = size;

    if (props & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
        VkResult map_res = vkMapMemory(ctx->device, out->mem, 0, VK_WHOLE_SIZE, 0, &out->mapped);
        if (map_res != VK_SUCCESS) {
            vkDestroyBuffer(ctx->device, out->buf, NULL);
            vkFreeMemory(ctx->device, out->mem, NULL);
            out->mapped = NULL;
            return false;
        }
    } else {
        out->mapped = NULL;
    }

    out->valid = true;
    return true;
}

static bool qicf_vk_is_bvh_pipeline_valid(struct qicf_vk_context *ctx) {
    return ctx->bvh_pipeline.valid;
}

bool qicf_vk_has_software_fallback_pipeline(struct qicf_vk_context *ctx) {
    for (uint32_t i = 0; i < ctx->num_shaders; i++) {
        if (ctx->shaders[i].valid && ctx->shaders[i].path &&
            strstr(ctx->shaders[i].path, "bvh_software_traverse")) {
            return true;
        }
    }
    return false;
}

static void qicf_vk_destroy_buffer(VkDevice dev, struct qicf_vk_buffer *buf);

struct qicf_vk_model_data *qicf_vk_model_data_alloc(void) {
    struct qicf_vk_model_data *md = calloc(1, sizeof(*md));
    if (md) md->valid = true;
    return md;
}

void qicf_vk_model_data_free(VkDevice dev, struct qicf_vk_model_data *md) {
    if (!md || !md->valid) return;
    if (md->bvh_buffer.valid) qicf_vk_destroy_buffer(dev, &md->bvh_buffer);
    if (md->blocks_buffer.valid) qicf_vk_destroy_buffer(dev, &md->blocks_buffer);
    if (md->nodemap_buffer.valid) qicf_vk_destroy_buffer(dev, &md->nodemap_buffer);
    if (md->nodes_buffer.valid) qicf_vk_destroy_buffer(dev, &md->nodes_buffer);
    free(md);
}

static void qicf_vk_destroy_buffer(VkDevice dev, struct qicf_vk_buffer *buf) {
    if (!buf->valid) return;
    if (buf->mapped) vkUnmapMemory(dev, buf->mem);
    vkDestroyBuffer(dev, buf->buf, NULL);
    vkFreeMemory(dev, buf->mem, NULL);
    memset(buf, 0, sizeof(*buf));
}

struct qicf_vk_context *qicf_vk_init(void) {
    struct qicf_vk_context *ctx = calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;

    ctx->instance = create_instance();
    if (!ctx->instance) { free(ctx); return NULL; }

    ctx->phys_dev = pick_physical_device(ctx->instance,
                                          &ctx->has_ray_query,
                                          &ctx->has_float16);
    if (!ctx->phys_dev) {
        vkDestroyInstance(ctx->instance, NULL);
        free(ctx);
        return NULL;
    }

    ctx->device = create_device(ctx->phys_dev, &ctx->queue_family, ctx->has_ray_query, ctx->has_float16);
    if (!ctx->device) {
        vkDestroyInstance(ctx->instance, NULL);
        free(ctx);
        return NULL;
    }

    vkGetDeviceQueue(ctx->device, ctx->queue_family, 0, &ctx->queue);

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = ctx->queue_family,
    };
    vkCreateCommandPool(ctx->device, &cpci, NULL, &ctx->cmd_pool);

    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = ctx->cmd_pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    vkAllocateCommandBuffers(ctx->device, &cbai, &ctx->cmd_buf);

    VkFenceCreateInfo fci = {
        .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
        .flags = VK_FENCE_CREATE_SIGNALED_BIT,
    };
    vkCreateFence(ctx->device, &fci, NULL, &ctx->fence);

    return ctx;
}

void qicf_vk_free(struct qicf_vk_context *ctx) {
    if (!ctx) return;

    vkDeviceWaitIdle(ctx->device);

    qicf_vk_unload_shaders(ctx);

    for (uint32_t i = 0; i < QICF_VK_MAX_BUFFERS; i++) {
        qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[i]);
    }

    if (ctx->bvh_pipeline.valid) {
        vkDestroyPipeline(ctx->device, ctx->bvh_pipeline.pipeline, NULL);
        vkDestroyPipelineLayout(ctx->device, ctx->bvh_pipeline.layout, NULL);
        vkDestroyDescriptorPool(ctx->device, ctx->bvh_pipeline.desc_pool, NULL);
        vkDestroyDescriptorSetLayout(ctx->device, ctx->bvh_pipeline.desc_layout, NULL);
    }
    if (ctx->ray_pipeline.valid) {
        vkDestroyPipeline(ctx->device, ctx->ray_pipeline.pipeline, NULL);
        vkDestroyPipelineLayout(ctx->device, ctx->ray_pipeline.layout, NULL);
        vkDestroyDescriptorPool(ctx->device, ctx->ray_pipeline.desc_pool, NULL);
        vkDestroyDescriptorSetLayout(ctx->device, ctx->ray_pipeline.desc_layout, NULL);
    }
    if (ctx->software_ray_pipeline.valid) {
        vkDestroyPipeline(ctx->device, ctx->software_ray_pipeline.pipeline, NULL);
        vkDestroyPipelineLayout(ctx->device, ctx->software_ray_pipeline.layout, NULL);
        vkDestroyDescriptorPool(ctx->device, ctx->software_ray_pipeline.desc_pool, NULL);
        vkDestroyDescriptorSetLayout(ctx->device, ctx->software_ray_pipeline.desc_layout, NULL);
    }
    if (ctx->dequant_pipeline.valid) {
        vkDestroyPipeline(ctx->device, ctx->dequant_pipeline.pipeline, NULL);
        vkDestroyPipelineLayout(ctx->device, ctx->dequant_pipeline.layout, NULL);
        vkDestroyDescriptorPool(ctx->device, ctx->dequant_pipeline.desc_pool, NULL);
        vkDestroyDescriptorSetLayout(ctx->device, ctx->dequant_pipeline.desc_layout, NULL);
    }
    if (ctx->matmul_pipeline.valid) {
        vkDestroyPipeline(ctx->device, ctx->matmul_pipeline.pipeline, NULL);
        vkDestroyPipelineLayout(ctx->device, ctx->matmul_pipeline.layout, NULL);
        vkDestroyDescriptorPool(ctx->device, ctx->matmul_pipeline.desc_pool, NULL);
        vkDestroyDescriptorSetLayout(ctx->device, ctx->matmul_pipeline.desc_layout, NULL);
    }
    if (ctx->attention_pipeline.valid) {
        vkDestroyPipeline(ctx->device, ctx->attention_pipeline.pipeline, NULL);
        vkDestroyPipelineLayout(ctx->device, ctx->attention_pipeline.layout, NULL);
        vkDestroyDescriptorPool(ctx->device, ctx->attention_pipeline.desc_pool, NULL);
        vkDestroyDescriptorSetLayout(ctx->device, ctx->attention_pipeline.desc_layout, NULL);
    }
    if (ctx->backward_pipeline.valid) {
        vkDestroyPipeline(ctx->device, ctx->backward_pipeline.pipeline, NULL);
        vkDestroyPipelineLayout(ctx->device, ctx->backward_pipeline.layout, NULL);
        vkDestroyDescriptorPool(ctx->device, ctx->backward_pipeline.desc_pool, NULL);
        vkDestroyDescriptorSetLayout(ctx->device, ctx->backward_pipeline.desc_layout, NULL);
    }

    vkDestroyFence(ctx->device, ctx->fence, NULL);
    vkFreeCommandBuffers(ctx->device, ctx->cmd_pool, 1, &ctx->cmd_buf);
    vkDestroyCommandPool(ctx->device, ctx->cmd_pool, NULL);
    vkDestroyDevice(ctx->device, NULL);
    vkDestroyInstance(ctx->instance, NULL);
    free(ctx);
}

bool qicf_vk_is_ray_query_supported(struct qicf_vk_context *ctx) {
    return ctx->has_ray_query;
}

bool qicf_vk_load_shader_spv(struct qicf_vk_context *ctx,
                              const char *path,
                              enum qicf_vk_shader_stage stage) {
    if (ctx->num_shaders >= QICF_VK_MAX_SHADERS) return false;

    VkShaderModule module = load_spirv(ctx->device, path);
    if (!module) return false;

    struct qicf_vk_shader *s = &ctx->shaders[ctx->num_shaders++];
    s->module = module;
    s->stage = stage;
    s->path = strdup(path);
    s->valid = true;
    return true;
}

void qicf_vk_unload_shaders(struct qicf_vk_context *ctx) {
    for (uint32_t i = 0; i < ctx->num_shaders; i++) {
        if (ctx->shaders[i].valid) {
            vkDestroyShaderModule(ctx->device, ctx->shaders[i].module, NULL);
            free(ctx->shaders[i].path);
        }
    }
    ctx->num_shaders = 0;
}

static bool qicf_vk_create_compute_pipeline(
    struct qicf_vk_context *ctx,
    VkShaderModule shader,
    const char *entry_point,
    VkDescriptorSetLayoutBinding *bindings,
    uint32_t num_bindings,
    struct qicf_vk_pipeline *out)
{
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = num_bindings,
        .pBindings = bindings,
    };
    if (vkCreateDescriptorSetLayout(ctx->device, &dslci, NULL, &out->desc_layout) != VK_SUCCESS)
        return false;

    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &out->desc_layout,
    };

    VkPushConstantRange push = {
        .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        .offset = 0,
        .size = 64,
    };
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &push;

    if (vkCreatePipelineLayout(ctx->device, &plci, NULL, &out->layout) != VK_SUCCESS) {
        vkDestroyDescriptorSetLayout(ctx->device, out->desc_layout, NULL);
        return false;
    }

    VkDescriptorPoolSize pool_sizes[QICF_VK_MAX_DESCRIPTORS];
    uint32_t pool_size_count = 0;
    for (uint32_t i = 0; i < num_bindings; i++) {
        bool found = false;
        for (uint32_t j = 0; j < pool_size_count; j++) {
            if (pool_sizes[j].type == bindings[i].descriptorType) {
                pool_sizes[j].descriptorCount += bindings[i].descriptorCount;
                found = true;
                break;
            }
        }
        if (!found) {
            pool_sizes[pool_size_count].type = bindings[i].descriptorType;
            pool_sizes[pool_size_count].descriptorCount = bindings[i].descriptorCount;
            pool_size_count++;
        }
    }

    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = pool_size_count,
        .pPoolSizes = pool_sizes,
    };
    if (vkCreateDescriptorPool(ctx->device, &dpci, NULL, &out->desc_pool) != VK_SUCCESS) {
        vkDestroyPipelineLayout(ctx->device, out->layout, NULL);
        vkDestroyDescriptorSetLayout(ctx->device, out->desc_layout, NULL);
        return false;
    }

    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = out->desc_pool,
        .descriptorSetCount = 1,
        .pSetLayouts = &out->desc_layout,
    };
    if (vkAllocateDescriptorSets(ctx->device, &dsai, &out->desc_set) != VK_SUCCESS) {
        vkDestroyDescriptorPool(ctx->device, out->desc_pool, NULL);
        vkDestroyPipelineLayout(ctx->device, out->layout, NULL);
        vkDestroyDescriptorSetLayout(ctx->device, out->desc_layout, NULL);
        return false;
    }

    VkPipelineShaderStageCreateInfo ssci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_COMPUTE_BIT,
        .module = shader,
        .pName = entry_point,
    };

    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = ssci,
        .layout = out->layout,
    };

    if (vkCreateComputePipelines(ctx->device, VK_NULL_HANDLE, 1, &cpci, NULL, &out->pipeline) != VK_SUCCESS) {
        vkDestroyDescriptorPool(ctx->device, out->desc_pool, NULL);
        vkDestroyPipelineLayout(ctx->device, out->layout, NULL);
        vkDestroyDescriptorSetLayout(ctx->device, out->desc_layout, NULL);
        return false;
    }

    out->valid = true;
    return true;
}

static void qicf_vk_update_descriptors(struct qicf_vk_context *ctx,
                                        VkDescriptorSet set,
                                        VkDescriptorSetLayoutBinding *bindings,
                                        uint32_t num_bindings,
                                        VkBuffer *buffers)
{
    VkWriteDescriptorSet writes[QICF_VK_MAX_DESCRIPTORS] = {0};
    VkDescriptorBufferInfo buf_infos[QICF_VK_MAX_DESCRIPTORS] = {0};

    for (uint32_t i = 0; i < num_bindings; i++) {
        buf_infos[i].buffer = buffers[i];
        buf_infos[i].offset = 0;
        buf_infos[i].range = VK_WHOLE_SIZE;

        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set;
        writes[i].dstBinding = bindings[i].binding;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = bindings[i].descriptorType;
        writes[i].pBufferInfo = &buf_infos[i];
    }

    vkUpdateDescriptorSets(ctx->device, num_bindings, writes, 0, NULL);
}

static bool qicf_vk_one_shot_compute(struct qicf_vk_context *ctx,
                                      VkPipeline pipeline,
                                      VkPipelineLayout layout,
                                      VkDescriptorSet desc_set,
                                      uint32_t group_x, uint32_t group_y, uint32_t group_z,
                                      const void *push_data, size_t push_size)
{
    VkCommandBufferBeginInfo cbbi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    vkBeginCommandBuffer(ctx->cmd_buf, &cbbi);

    vkCmdBindPipeline(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE,
                             layout, 0, 1, &desc_set, 0, NULL);

    if (push_data && push_size > 0) {
        vkCmdPushConstants(ctx->cmd_buf, layout, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, push_size, push_data);
    }

    vkCmdDispatch(ctx->cmd_buf, group_x, group_y, group_z);
    vkEndCommandBuffer(ctx->cmd_buf);

    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &ctx->cmd_buf,
    };

    vkResetFences(ctx->device, 1, &ctx->fence);
    VkResult res = vkQueueSubmit(ctx->queue, 1, &si, ctx->fence);
    if (res != VK_SUCCESS) {
        return false;
    }

    VkResult wait_res = vkWaitForFences(ctx->device, 1, &ctx->fence, VK_TRUE, UINT64_MAX);
    if (wait_res != VK_SUCCESS) {
        return false;
    }
    return true;
}

// --- BVH Build Pipeline ---

bool qicf_vk_create_bvh_build_pipeline(struct qicf_vk_context *ctx) {
    VkShaderModule shader = NULL;
    for (uint32_t i = 0; i < ctx->num_shaders; i++) {
        if (ctx->shaders[i].valid && ctx->shaders[i].path &&
            strstr(ctx->shaders[i].path, "bvh_build")) {
            shader = ctx->shaders[i].module;
            break;
        }
    }
    if (!shader) return false;

    VkDescriptorSetLayoutBinding bindings[] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
    };

    return qicf_vk_create_compute_pipeline(ctx, shader, "main",
                                            bindings, 3, &ctx->bvh_pipeline);
}

bool qicf_vk_build_bvh(struct qicf_vk_context *ctx,
                        struct qicf_context *model_ctx,
                        const struct qicf_vk_aabb *aabbs,
                        const uint64_t *block_ids,
                        const uint64_t *node_offsets,
                        const uint64_t *node_counts,
                        uint64_t num_blocks)
{
    if (!ctx->bvh_pipeline.valid) return false;
    if (num_blocks == 0 || num_blocks > QICF_VK_MAX_BLOCKS) return false;

    struct qicf_vk_model_data *md = model_ctx->backend_data;
    if (!md) {
        md = qicf_vk_model_data_alloc();
        if (!md) return false;
        model_ctx->backend_data = md;
    }

    // Block input buffer: aligned to std430 layout (vec3 aligns to 16 bytes)
    struct {
        float    min[4];
        float    max[4];
        uint32_t block_id;
        uint32_t node_offset;
        uint32_t node_count;
        uint32_t pad0;
    } block_input[QICF_VK_MAX_BLOCKS];

    for (uint64_t i = 0; i < num_blocks; i++) {
        block_input[i].min[0] = aabbs[i].min_x;
        block_input[i].min[1] = aabbs[i].min_y;
        block_input[i].min[2] = aabbs[i].min_z;
        block_input[i].min[3] = 0.0f;
        block_input[i].max[0] = aabbs[i].max_x;
        block_input[i].max[1] = aabbs[i].max_y;
        block_input[i].max[2] = aabbs[i].max_z;
        block_input[i].max[3] = 0.0f;
        block_input[i].block_id = (uint32_t)block_ids[i];
        block_input[i].node_offset = (uint32_t)node_offsets[i];
        block_input[i].node_count = (uint32_t)node_counts[i];
        block_input[i].pad0 = 0;
    }

    size_t bvh_size = QICF_VK_MAX_BLOCKS * 4096;

    // Allocate persistent input blocks buffer (host-visible)
    if (!md->blocks_buffer.valid) {
        if (!qicf_vk_create_buffer(ctx, sizeof(block_input),
                                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                    VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                    &md->blocks_buffer))
            return false;
    }
    memcpy(md->blocks_buffer.mapped, block_input, sizeof(block_input));

    // Allocate persistent BVH output buffer (device-local)
    if (!md->bvh_buffer.valid) {
        if (!qicf_vk_create_buffer(ctx, bvh_size,
                                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                    &md->bvh_buffer))
            return false;
    }

    // Allocate persistent nodemap buffer (host-visible, 4096 bytes aligned)
    if (!md->nodemap_buffer.valid) {
        if (!qicf_vk_create_buffer(ctx, 4096,
                                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                    &md->nodemap_buffer))
            return false;
    }

    // Allocate persistent nodes_buffer for core node coordinates
    uint64_t upload_nodes = model_ctx->n_nodes > 0 ? model_ctx->n_nodes : 1;
    size_t nodes_buf_size = upload_nodes * sizeof(struct { float coord[4]; float radius; });
    if (!md->nodes_buffer.valid) {
        if (!qicf_vk_create_buffer(ctx, nodes_buf_size,
                                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                    VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                    VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                    &md->nodes_buffer))
            return false;
    }
    
    struct {
        float coord[4];
        float radius;
    } *gpu_nodes = (void *)md->nodes_buffer.mapped;
    if (gpu_nodes) {
        if (model_ctx->n_nodes > 0) {
            for (uint64_t i = 0; i < model_ctx->n_nodes; i++) {
                gpu_nodes[i].coord[0] = (float)model_ctx->nodes[i].info.coord.x;
                gpu_nodes[i].coord[1] = (float)model_ctx->nodes[i].info.coord.y;
                gpu_nodes[i].coord[2] = (float)model_ctx->nodes[i].info.coord.z;
                gpu_nodes[i].coord[3] = 0.0f;
                gpu_nodes[i].radius = 1.5f; // Standard default radius for sphere checks
            }
        } else {
            gpu_nodes[0].coord[0] = 0.0f;
            gpu_nodes[0].coord[1] = 0.0f;
            gpu_nodes[0].coord[2] = 0.0f;
            gpu_nodes[0].coord[3] = 0.0f;
            gpu_nodes[0].radius = 1.0f;
        }
    }

    uint32_t *nodemap_data = (uint32_t *)md->nodemap_buffer.mapped;
    if (nodemap_data) {
        for (uint64_t i = 0; i < num_blocks; i++) {
            nodemap_data[i * 2] = (uint32_t)node_offsets[i];
            nodemap_data[i * 2 + 1] = (uint32_t)node_counts[i];
        }
        nodemap_data[num_blocks * 2] = 0; // base_id
    }

    // Use temporary count buffer
    int slot_cnt = qicf_vk_alloc_buffer_slot(ctx);
    if (slot_cnt < 0) return false;

    if (!qicf_vk_create_buffer(ctx, 16,
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                &ctx->buffers[slot_cnt]))
        return false;

    memset(ctx->buffers[slot_cnt].mapped, 0, 16);

    VkBuffer bufs[] = {
        md->blocks_buffer.buf,
        md->bvh_buffer.buf,
        ctx->buffers[slot_cnt].buf,
    };

    VkDescriptorSetLayoutBinding bindings[] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
    };

    qicf_vk_update_descriptors(ctx, ctx->bvh_pipeline.desc_set, bindings, 3, bufs);

    struct {
        uint32_t num_blocks;
        uint32_t max_depth;
        float cost_traversal;
        float cost_intersection;
    } push_consts = { (uint32_t)num_blocks, 32, 1.0f, 1.0f };

    bool ok = qicf_vk_one_shot_compute(ctx, ctx->bvh_pipeline.pipeline,
                                        ctx->bvh_pipeline.layout,
                                        ctx->bvh_pipeline.desc_set,
                                        1, 1, 1,
                                        &push_consts, sizeof(push_consts));

    if (ok) {
        uint64_t *cnt = ctx->buffers[slot_cnt].mapped;
        md->bvh_node_count = cnt ? cnt[0] : 0;
        md->num_blocks = num_blocks;
    }

    qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_cnt]);

    return ok;
}

// --- Ray Query Pipeline ---

bool qicf_vk_create_ray_query_pipeline(struct qicf_vk_context *ctx) {
    VkShaderModule shader = NULL;
    for (uint32_t i = 0; i < ctx->num_shaders; i++) {
        if (ctx->shaders[i].valid && ctx->shaders[i].path &&
            strstr(ctx->shaders[i].path, "ray_activation")) {
            shader = ctx->shaders[i].module;
            break;
        }
    }
    if (!shader) return false;

    VkDescriptorSetLayoutBinding bindings[] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
    };

    return qicf_vk_create_compute_pipeline(ctx, shader, "main",
                                            bindings, 4, &ctx->ray_pipeline);
}

bool qicf_vk_dispatch_rays(struct qicf_vk_context *ctx,
                            struct qicf_context *model_ctx,
                            const struct qicf_vk_ray *rays,
                            uint64_t num_rays,
                            struct qicf_vk_hit *hits,
                            uint64_t *out_num_active)
{
    if (!ctx->ray_pipeline.valid) { return false; }
    if (num_rays == 0 || num_rays > QICF_VK_MAX_RAYS) { return false; }

    struct qicf_vk_model_data *md = model_ctx ? model_ctx->backend_data : NULL;
    if (!md || !md->valid) { return false; }

    // Ray structure aligned to std430 layout
    struct {
        float    origin[4];
        float    tmin;
        float    pad_after_tmin[3];
        float    direction[4];
        float    tmax;
        uint32_t token_id;
        uint32_t query_id;
        uint32_t pad0;
        uint32_t pad1;
        uint32_t pad2[3];
    } aligned_rays[QICF_VK_MAX_RAYS];

    for (uint64_t i = 0; i < num_rays; i++) {
        aligned_rays[i].origin[0] = rays[i].origin_x;
        aligned_rays[i].origin[1] = rays[i].origin_y;
        aligned_rays[i].origin[2] = rays[i].origin_z;
        aligned_rays[i].origin[3] = 0.0f;
        aligned_rays[i].tmin = rays[i].tmin;
        aligned_rays[i].direction[0] = rays[i].dir_x;
        aligned_rays[i].direction[1] = rays[i].dir_y;
        aligned_rays[i].direction[2] = rays[i].dir_z;
        aligned_rays[i].direction[3] = 0.0f;
        aligned_rays[i].tmax = rays[i].tmax;
        aligned_rays[i].token_id = rays[i].token_id;
        aligned_rays[i].query_id = rays[i].query_id;
        aligned_rays[i].pad0 = 0;
        aligned_rays[i].pad1 = 0;
    }

    size_t rays_size = (sizeof(aligned_rays[0]) * num_rays + 255) & ~255;
    size_t hits_size = (sizeof(struct qicf_vk_hit) * num_rays + 255) & ~255;

    int slot_rays = qicf_vk_alloc_buffer_slot(ctx);
    if (slot_rays < 0) return false;

    if (!qicf_vk_create_buffer(ctx, rays_size,
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                &ctx->buffers[slot_rays]))
        return false;

    int slot_hits = qicf_vk_alloc_buffer_slot(ctx);
    if (slot_hits < 0) {
        qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_rays]);
        return false;
    }

    if (!qicf_vk_create_buffer(ctx, hits_size,
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                &ctx->buffers[slot_hits])) {
        qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_rays]);
        return false;
    }

    memcpy(ctx->buffers[slot_rays].mapped, aligned_rays, sizeof(aligned_rays[0]) * num_rays);
    memset(ctx->buffers[slot_hits].mapped, 0, hits_size);

    // Bind persistent buffers from model data (no uninitialized device-local buffers)
    VkBuffer bufs[] = {
        ctx->buffers[slot_rays].buf,
        md->blocks_buffer.buf,
        ctx->buffers[slot_hits].buf,
        md->nodemap_buffer.buf,
    };

    VkDescriptorSetLayoutBinding bindings[] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
    };

    qicf_vk_update_descriptors(ctx, ctx->ray_pipeline.desc_set, bindings, 4, bufs);

    struct {
        uint32_t num_rays;
        uint32_t num_blocks;
        float glow_threshold;
        float activation_decay;
    } push_consts = { (uint32_t)num_rays, (uint32_t)md->num_blocks, 0.3f, 0.5f };

    uint32_t groups = (num_rays + 63) / 64;
    bool ok = qicf_vk_one_shot_compute(ctx, ctx->ray_pipeline.pipeline,
                                        ctx->ray_pipeline.layout,
                                        ctx->ray_pipeline.desc_set,
                                        groups, 1, 1,
                                        &push_consts, sizeof(push_consts));

    if (ok) {
        memcpy(hits, ctx->buffers[slot_hits].mapped, hits_size);
        uint64_t active = 0;
        for (uint64_t i = 0; i < num_rays; i++) {
            if (hits[i].hit) active++;
        }
        *out_num_active = active;
    }

    qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_rays]);
    qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_hits]);

    return ok;
}

// --- Dequant Pipeline ---

bool qicf_vk_create_dequant_pipeline(struct qicf_vk_context *ctx,
                                     enum olm_type quant_type)
{
    (void)quant_type;
    VkShaderModule shader = NULL;
    for (uint32_t i = 0; i < ctx->num_shaders; i++) {
        if (ctx->shaders[i].valid && ctx->shaders[i].path &&
            strstr(ctx->shaders[i].path, "dequant_q4_0")) {
            shader = ctx->shaders[i].module;
            break;
        }
    }
    if (!shader) return false;

    VkDescriptorSetLayoutBinding bindings[] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
    };

    return qicf_vk_create_compute_pipeline(ctx, shader, "main",
                                            bindings, 2, &ctx->dequant_pipeline);
}

bool qicf_vk_dequant(struct qicf_vk_context *ctx,
                      const void *input, size_t input_size,
                      enum olm_type quant_type,
                      void *output, size_t output_size)
{
    (void)quant_type;
    if (!ctx->dequant_pipeline.valid) return false;
    if (!input || !output || input_size == 0 || output_size == 0) return false;

    int slot_in = qicf_vk_alloc_buffer_slot(ctx);
    if (slot_in < 0) return false;

    if (!qicf_vk_create_buffer(ctx, input_size,
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                &ctx->buffers[slot_in]))
        return false;

    int slot_out = qicf_vk_alloc_buffer_slot(ctx);
    if (slot_out < 0) {
        qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_in]);
        return false;
    }

    if (!qicf_vk_create_buffer(ctx, output_size,
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                &ctx->buffers[slot_out])) {
        qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_in]);
        return false;
    }

    memcpy(ctx->buffers[slot_in].mapped, input, input_size);

    VkBuffer bufs[] = {
        ctx->buffers[slot_in].buf,
        ctx->buffers[slot_out].buf,
    };

    VkDescriptorSetLayoutBinding bindings[] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
    };

    qicf_vk_update_descriptors(ctx, ctx->dequant_pipeline.desc_set, bindings, 2, bufs);

    uint32_t groups = (output_size / sizeof(float) + 255) / 256;
    bool ok = qicf_vk_one_shot_compute(ctx, ctx->dequant_pipeline.pipeline,
                                        ctx->dequant_pipeline.layout,
                                        ctx->dequant_pipeline.desc_set,
                                        groups, 1, 1, NULL, 0);

    if (ok) {
        memcpy(output, ctx->buffers[slot_out].mapped, output_size);
    }

    qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_in]);
    qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_out]);

    return ok;
}

// --- Software BVH Traversal Pipeline (Fallback) ---

bool qicf_vk_create_software_ray_pipeline(struct qicf_vk_context *ctx) {
    VkShaderModule shader = NULL;
    for (uint32_t i = 0; i < ctx->num_shaders; i++) {
        if (ctx->shaders[i].valid && ctx->shaders[i].path &&
            strstr(ctx->shaders[i].path, "bvh_software_traverse")) {
            shader = ctx->shaders[i].module;
            break;
        }
    }
    if (!shader) return false;

    VkDescriptorSetLayoutBinding bindings[] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
    };

    return qicf_vk_create_compute_pipeline(ctx, shader, "main",
                                            bindings, 4, &ctx->software_ray_pipeline);
}

bool qicf_vk_dispatch_software_rays(struct qicf_vk_context *ctx,
                                     struct qicf_context *model_ctx,
                                     const struct qicf_vk_ray *rays,
                                     uint64_t num_rays,
                                     struct qicf_vk_hit *hits,
                                     uint64_t *out_num_active)
{
    if (!ctx->software_ray_pipeline.valid) return false;
    if (num_rays == 0 || num_rays > QICF_VK_MAX_RAYS) return false;

    struct qicf_vk_model_data *md = model_ctx ? model_ctx->backend_data : NULL;
    if (!md || !md->valid) return false;

    // Only rays and hits are per-dispatch; bvh, blocks, nodemap are persistent
    int slot_rays = qicf_vk_alloc_buffer_slot(ctx);
    int slot_hits = qicf_vk_alloc_buffer_slot(ctx);

    if (slot_rays < 0 || slot_hits < 0)
        return false;

    size_t rays_size = sizeof(struct qicf_vk_ray) * num_rays;
    size_t hits_size = sizeof(struct qicf_vk_hit) * num_rays;

    if (!qicf_vk_create_buffer(ctx, rays_size,
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                &ctx->buffers[slot_rays]))
        return false;

    if (!qicf_vk_create_buffer(ctx, hits_size,
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                &ctx->buffers[slot_hits])) {
        qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_rays]);
        return false;
    }

    memcpy(ctx->buffers[slot_rays].mapped, rays, rays_size);
    memset(ctx->buffers[slot_hits].mapped, 0, hits_size);

    // Bind persistent buffers from model_data (BVH, blocks, nodemap)
    VkBuffer bufs[] = {
        ctx->buffers[slot_rays].buf,
        md->bvh_buffer.buf,
        ctx->buffers[slot_hits].buf,
        md->blocks_buffer.buf,
    };

    VkDescriptorSetLayoutBinding bindings[] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
    };

    qicf_vk_update_descriptors(ctx, ctx->software_ray_pipeline.desc_set, bindings, 4, bufs);

    struct {
        uint32_t num_rays;
        uint32_t num_blocks;
        float glow_threshold;
        float activation_decay;
    } push_consts = { (uint32_t)num_rays, (uint32_t)md->num_blocks, 0.3f, 0.5f };

    uint32_t groups = (num_rays + 63) / 64;
    bool ok = qicf_vk_one_shot_compute(ctx, ctx->software_ray_pipeline.pipeline,
                                         ctx->software_ray_pipeline.layout,
                                         ctx->software_ray_pipeline.desc_set,
                                         groups, 1, 1,
                                         &push_consts, sizeof(push_consts));

    if (ok) {
        memcpy(hits, ctx->buffers[slot_hits].mapped, hits_size);
        uint64_t active = 0;
        for (uint64_t i = 0; i < num_rays; i++) {
            if (hits[i].hit) active++;
        }
        *out_num_active = active;
    }

    qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_rays]);
    qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_hits]);

    return ok;
}

// --- MatMul Pipeline ---

bool qicf_vk_create_matmul_pipeline(struct qicf_vk_context *ctx) {
    VkShaderModule shader = NULL;
    for (uint32_t i = 0; i < ctx->num_shaders; i++) {
        if (ctx->shaders[i].valid && ctx->shaders[i].path &&
            strstr(ctx->shaders[i].path, "matmul")) {
            shader = ctx->shaders[i].module;
            break;
        }
    }
    if (!shader) return false;

    VkDescriptorSetLayoutBinding bindings[] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
    };

    return qicf_vk_create_compute_pipeline(ctx, shader, "main",
                                            bindings, 3, &ctx->matmul_pipeline);
}

bool qicf_vk_matmul(struct qicf_vk_context *ctx,
                     const void *a, size_t a_size,
                     const void *b, size_t b_size,
                     void *output, size_t output_size)
{
    if (!ctx->matmul_pipeline.valid) return false;
    if (!a || !b || !output) return false;

    int slot_a = qicf_vk_alloc_buffer_slot(ctx);
    if (slot_a < 0) return false;

    if (!qicf_vk_create_buffer(ctx, a_size,
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                &ctx->buffers[slot_a]))
        return false;

    int slot_b = qicf_vk_alloc_buffer_slot(ctx);
    if (slot_b < 0) {
        qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_a]);
        return false;
    }

    if (!qicf_vk_create_buffer(ctx, b_size,
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                &ctx->buffers[slot_b])) {
        qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_a]);
        return false;
    }

    int slot_c = qicf_vk_alloc_buffer_slot(ctx);
    if (slot_c < 0) {
        qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_a]);
        qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_b]);
        return false;
    }

    if (!qicf_vk_create_buffer(ctx, output_size,
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                &ctx->buffers[slot_c])) {
        qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_a]);
        qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_b]);
        return false;
    }

    memcpy(ctx->buffers[slot_a].mapped, a, a_size);

    VkBuffer bufs[] = {
        ctx->buffers[slot_a].buf,
        ctx->buffers[slot_b].buf,
        ctx->buffers[slot_c].buf,
    };

    VkDescriptorSetLayoutBinding bindings[] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
    };

    qicf_vk_update_descriptors(ctx, ctx->matmul_pipeline.desc_set, bindings, 3, bufs);

    uint32_t groups = 1;
    bool ok = qicf_vk_one_shot_compute(ctx, ctx->matmul_pipeline.pipeline,
                                        ctx->matmul_pipeline.layout,
                                        ctx->matmul_pipeline.desc_set,
                                        groups, 1, 1, NULL, 0);

    if (ok) {
        memcpy(output, ctx->buffers[slot_c].mapped, output_size);
    }

    qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_a]);
    qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_b]);
    qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_c]);

    return ok;
}

void qicf_vk_free_model_data_helper(struct qicf_vk_context *vk_ctx, struct qicf_context *model_ctx) {
    if (!vk_ctx || !model_ctx || !model_ctx->backend_data) return;
    qicf_vk_model_data_free(vk_ctx->device, model_ctx->backend_data);
    model_ctx->backend_data = NULL;
}

bool qicf_vk_create_attention_pipeline(struct qicf_vk_context *ctx) {
    VkShaderModule shader = NULL;
    for (uint32_t i = 0; i < ctx->num_shaders; i++) {
        if (ctx->shaders[i].valid && ctx->shaders[i].path &&
            strstr(ctx->shaders[i].path, "bvh_attention")) {
            shader = ctx->shaders[i].module;
            break;
        }
    }
    if (!shader) return false;

    VkDescriptorSetLayoutBinding bindings[] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}, // Rays
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}, // BVH Input
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}, // Keys Buffer
        {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}, // Values Buffer
        {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}, // Outputs
        {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}, // NodeCoords
    };

    return qicf_vk_create_compute_pipeline(ctx, shader, "main",
                                            bindings, 6, &ctx->attention_pipeline);
}

bool qicf_vk_dispatch_attention(struct qicf_vk_context *ctx,
                                 struct qicf_context *model_ctx,
                                 const struct qicf_vk_ray *rays,
                                 uint64_t num_rays,
                                 const float *keys, size_t keys_size,
                                 const float *values, size_t values_size,
                                 void *outputs, size_t outputs_size)
{
    if (!ctx->attention_pipeline.valid) { return false; }
    if (num_rays == 0 || num_rays > QICF_VK_MAX_RAYS) { return false; }

    struct qicf_vk_model_data *md = model_ctx ? model_ctx->backend_data : NULL;
    if (!md || !md->valid) { return false; }

    // Align Rays to std430 layout
    struct {
        float    origin[4];
        float    tmin;
        float    pad_after_tmin[3];
        float    direction[4];
        float    tmax;
        uint32_t token_id;
        uint32_t query_id;
        uint32_t pad0;
        uint32_t pad1;
        uint32_t pad2[3];
    } aligned_rays[QICF_VK_MAX_RAYS];

    for (uint64_t i = 0; i < num_rays; i++) {
        aligned_rays[i].origin[0] = rays[i].origin_x;
        aligned_rays[i].origin[1] = rays[i].origin_y;
        aligned_rays[i].origin[2] = rays[i].origin_z;
        aligned_rays[i].origin[3] = 0.0f;
        aligned_rays[i].tmin = rays[i].tmin;
        aligned_rays[i].direction[0] = rays[i].dir_x;
        aligned_rays[i].direction[1] = rays[i].dir_y;
        aligned_rays[i].direction[2] = rays[i].dir_z;
        aligned_rays[i].direction[3] = 0.0f;
        aligned_rays[i].tmax = rays[i].tmax;
        aligned_rays[i].token_id = rays[i].token_id;
        aligned_rays[i].query_id = rays[i].query_id;
        aligned_rays[i].pad0 = 0;
        aligned_rays[i].pad1 = 0;
    }

    size_t rays_size = (sizeof(aligned_rays[0]) * num_rays + 255) & ~255;
    size_t keys_aligned_size = (keys_size + 255) & ~255;
    size_t values_aligned_size = (values_size + 255) & ~255;
    size_t out_aligned_size = (outputs_size + 255) & ~255;

    int slot_rays = qicf_vk_alloc_buffer_slot(ctx);
    if (slot_rays < 0) return false;
    if (!qicf_vk_create_buffer(ctx, rays_size,
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                &ctx->buffers[slot_rays]))
        return false;

    int slot_keys = qicf_vk_alloc_buffer_slot(ctx);
    if (slot_keys < 0) {
        qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_rays]);
        return false;
    }
    if (!qicf_vk_create_buffer(ctx, keys_aligned_size,
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                &ctx->buffers[slot_keys])) {
        qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_rays]);
        return false;
    }

    int slot_values = qicf_vk_alloc_buffer_slot(ctx);
    if (slot_values < 0) {
        qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_rays]);
        qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_keys]);
        return false;
    }
    if (!qicf_vk_create_buffer(ctx, values_aligned_size,
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                &ctx->buffers[slot_values])) {
        qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_rays]);
        qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_keys]);
        return false;
    }

    int slot_out = qicf_vk_alloc_buffer_slot(ctx);
    if (slot_out < 0) {
        qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_rays]);
        qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_keys]);
        qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_values]);
        return false;
    }
    if (!qicf_vk_create_buffer(ctx, out_aligned_size,
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                &ctx->buffers[slot_out])) {
        qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_rays]);
        qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_keys]);
        qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_values]);
        return false;
    }

    memcpy(ctx->buffers[slot_rays].mapped, aligned_rays, sizeof(aligned_rays[0]) * num_rays);
    memcpy(ctx->buffers[slot_keys].mapped, keys, keys_size);
    memcpy(ctx->buffers[slot_values].mapped, values, values_size);
    memset(ctx->buffers[slot_out].mapped, 0, out_aligned_size);

    VkBuffer bufs[] = {
        ctx->buffers[slot_rays].buf,
        md->bvh_buffer.buf,
        ctx->buffers[slot_keys].buf,
        ctx->buffers[slot_values].buf,
        ctx->buffers[slot_out].buf,
        md->nodes_buffer.buf,
    };

    VkDescriptorSetLayoutBinding bindings[] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
    };

    qicf_vk_update_descriptors(ctx, ctx->attention_pipeline.desc_set, bindings, 6, bufs);

    struct {
        uint32_t num_rays;
        uint32_t head_dim;
        uint32_t num_heads;
        uint32_t num_kv_heads;
    } push_consts = { (uint32_t)num_rays, 128, 32, 8 };

    uint32_t groups = (num_rays + 63) / 64;
    bool ok = qicf_vk_one_shot_compute(ctx, ctx->attention_pipeline.pipeline,
                                        ctx->attention_pipeline.layout,
                                        ctx->attention_pipeline.desc_set,
                                        groups, 1, 1,
                                        &push_consts, sizeof(push_consts));

    if (ok) {
        memcpy(outputs, ctx->buffers[slot_out].mapped, outputs_size);
    }

    qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_rays]);
    qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_keys]);
    qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_values]);
    qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_out]);

    return ok;
}

bool qicf_vk_create_backward_pipeline(struct qicf_vk_context *ctx) {
    VkShaderModule shader = NULL;
    for (uint32_t i = 0; i < ctx->num_shaders; i++) {
        if (ctx->shaders[i].valid && ctx->shaders[i].path &&
            strstr(ctx->shaders[i].path, "bvh_backward")) {
            shader = ctx->shaders[i].module;
            break;
        }
    }
    if (!shader) return false;

    VkDescriptorSetLayoutBinding bindings[] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}, // Rays
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}, // Feedback Signals
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}, // NodeCoords
    };

    return qicf_vk_create_compute_pipeline(ctx, shader, "main",
                                            bindings, 3, &ctx->backward_pipeline);
}

bool qicf_vk_dispatch_backward(struct qicf_vk_context *ctx,
                                struct qicf_context *model_ctx,
                                const struct qicf_vk_ray *rays,
                                uint64_t num_rays,
                                const struct qicf_vk_feedback_signal *signals,
                                uint64_t num_signals,
                                float learning_rate)
{
    if (!ctx->backward_pipeline.valid) return false;
    if (num_rays == 0 || num_rays > QICF_VK_MAX_RAYS) return false;
    if (num_signals == 0) return false;

    struct qicf_vk_model_data *md = model_ctx ? model_ctx->backend_data : NULL;
    if (!md || !md->valid || !md->nodes_buffer.valid) return false;

    // Align Rays to std430 layout
    struct {
        float    origin[4];
        float    tmin;
        float    pad_after_tmin[3];
        float    direction[4];
        float    tmax;
        uint32_t token_id;
        uint32_t query_id;
        uint32_t pad0;
        uint32_t pad1;
        uint32_t pad2[3];
    } aligned_rays[QICF_VK_MAX_RAYS];

    for (uint64_t i = 0; i < num_rays; i++) {
        aligned_rays[i].origin[0] = rays[i].origin_x;
        aligned_rays[i].origin[1] = rays[i].origin_y;
        aligned_rays[i].origin[2] = rays[i].origin_z;
        aligned_rays[i].origin[3] = 0.0f;
        aligned_rays[i].tmin = rays[i].tmin;
        aligned_rays[i].direction[0] = rays[i].dir_x;
        aligned_rays[i].direction[1] = rays[i].dir_y;
        aligned_rays[i].direction[2] = rays[i].dir_z;
        aligned_rays[i].direction[3] = 0.0f;
        aligned_rays[i].tmax = rays[i].tmax;
        aligned_rays[i].token_id = rays[i].token_id;
        aligned_rays[i].query_id = rays[i].query_id;
        aligned_rays[i].pad0 = 0;
        aligned_rays[i].pad1 = 0;
    }

    size_t rays_size = (sizeof(aligned_rays[0]) * num_rays + 255) & ~255;
    size_t sigs_size = (sizeof(struct qicf_vk_feedback_signal) * num_signals + 255) & ~255;

    int slot_rays = qicf_vk_alloc_buffer_slot(ctx);
    if (slot_rays < 0) return false;
    if (!qicf_vk_create_buffer(ctx, rays_size,
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                &ctx->buffers[slot_rays]))
        return false;

    int slot_sigs = qicf_vk_alloc_buffer_slot(ctx);
    if (slot_sigs < 0) {
        qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_rays]);
        return false;
    }
    if (!qicf_vk_create_buffer(ctx, sigs_size,
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                &ctx->buffers[slot_sigs])) {
        qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_rays]);
        return false;
    }

    memcpy(ctx->buffers[slot_rays].mapped, aligned_rays, sizeof(aligned_rays[0]) * num_rays);
    memcpy(ctx->buffers[slot_sigs].mapped, signals, sizeof(signals[0]) * num_signals);

    VkBuffer bufs[] = {
        ctx->buffers[slot_rays].buf,
        ctx->buffers[slot_sigs].buf,
        md->nodes_buffer.buf,
    };

    VkDescriptorSetLayoutBinding bindings[] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
    };

    qicf_vk_update_descriptors(ctx, ctx->backward_pipeline.desc_set, bindings, 3, bufs);

    struct {
        uint32_t num_signals;
        float learning_rate;
        float attraction_coef;
        float repulsion_coef;
    } push_consts = { (uint32_t)num_signals, learning_rate, 1.0f, 1.0f };

    uint32_t groups = (num_signals + 63) / 64;
    bool ok = qicf_vk_one_shot_compute(ctx, ctx->backward_pipeline.pipeline,
                                        ctx->backward_pipeline.layout,
                                        ctx->backward_pipeline.desc_set,
                                        groups, 1, 1,
                                        &push_consts, sizeof(push_consts));

    // Copy modified node coords back to CPU memory if successful
    if (ok && model_ctx->nodes && model_ctx->n_nodes > 0) {
        struct {
            float coord[4];
            float radius;
        } *gpu_nodes = (void *)md->nodes_buffer.mapped;
        for (uint64_t i = 0; i < model_ctx->n_nodes; i++) {
            model_ctx->nodes[i].info.coord.x = (int32_t)gpu_nodes[i].coord[0];
            model_ctx->nodes[i].info.coord.y = (int32_t)gpu_nodes[i].coord[1];
            model_ctx->nodes[i].info.coord.z = (int32_t)gpu_nodes[i].coord[2];
        }
    }

    qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_rays]);
    qicf_vk_destroy_buffer(ctx->device, &ctx->buffers[slot_sigs]);

    return ok;
}
