// Minimal Vulkan compute runner. Script lines:
//   buf NAME BYTES [FILE]                      storage buffer, filled from FILE or with zeros
//   pass SHADER X Y Z BUFS [i:INT|f:FLOAT]...  one dispatch, BUFS = comma separated, bound in order; X = @NAME: indirect from buffer NAME
//   run LABEL REPS                             runs the passes since the last run REPS times, prints GPU time, clears the list
//   out NAME FILE                              writes a buffer
// VKRUN_DEVICE: part of the wanted device's name (default: the first discrete GPU, else the first real one); VKRUN_WARM: ms of warm-up per run
#include <vulkan/vulkan.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#define CHECK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "line %d: Vulkan error %d\n", __LINE__, r_); exit(1); } } while (0)
struct Buf { VkBuffer b; VkDeviceMemory m; size_t n; };
struct Pipe { VkPipeline p; VkPipelineLayout l; VkDescriptorSetLayout d; };
struct Pass { Pipe pipe; VkDescriptorSet set; uint32_t x, y, z; VkBuffer ind; std::vector<uint32_t> push; };
static VkDevice dev; static VkPhysicalDevice phys; static VkQueue q; static VkCommandBuffer cb;
static std::vector<char> slurp(const std::string & f) {
    std::ifstream s(f, std::ios::binary); if (!s) { fprintf(stderr, "cannot read %s\n", f.c_str()); exit(1); }
    return std::vector<char>(std::istreambuf_iterator<char>(s), {});
}
static Buf alloc(size_t n, uint32_t need, uint32_t avoid) {
    Buf r{}; r.n = n;
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bi.size = n;
    bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    CHECK(vkCreateBuffer(dev, &bi, nullptr, &r.b));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, r.b, &mr);
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    int best = -1, score = 99;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        const uint32_t f = mp.memoryTypes[i].propertyFlags; const int c = __builtin_popcount(f & avoid);
        if ((mr.memoryTypeBits >> i & 1) && (f & need) == need && c < score) { best = i; score = c; }
    }
    if (best < 0) { fprintf(stderr, "no suitable memory\n"); exit(1); }
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; ai.allocationSize = mr.size; ai.memoryTypeIndex = best;
    CHECK(vkAllocateMemory(dev, &ai, nullptr, &r.m)); CHECK(vkBindBufferMemory(dev, r.b, r.m, 0)); return r;
}
static void copy(VkBuffer from, VkBuffer to, size_t n) {
    VkCommandBufferBeginInfo b{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; CHECK(vkBeginCommandBuffer(cb, &b));
    VkBufferCopy c{0, 0, n}; vkCmdCopyBuffer(cb, from, to, 1, &c); CHECK(vkEndCommandBuffer(cb));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb; CHECK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE)); CHECK(vkQueueWaitIdle(q));
}
static const uint32_t HOST = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
static Buf make(size_t n, const std::vector<char> & d) {          // always in the device's own memory, filled through a host buffer
    n = (n + 255)/256*256; Buf r = alloc(n, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, HOST), h = alloc(n, HOST, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    void * p; CHECK(vkMapMemory(dev, h.m, 0, VK_WHOLE_SIZE, 0, &p)); memset(p, 0, n); if (!d.empty()) { memcpy(p, d.data(), d.size()); } vkUnmapMemory(dev, h.m);
    copy(h.b, r.b, n); vkDestroyBuffer(dev, h.b, nullptr); vkFreeMemory(dev, h.m, nullptr); return r;
}
static void save(const Buf & r, const std::string & f) {
    Buf h = alloc(r.n, HOST, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT); copy(r.b, h.b, r.n);
    void * p; CHECK(vkMapMemory(dev, h.m, 0, VK_WHOLE_SIZE, 0, &p)); std::ofstream(f, std::ios::binary).write((const char *) p, r.n); vkUnmapMemory(dev, h.m);
    vkDestroyBuffer(dev, h.b, nullptr); vkFreeMemory(dev, h.m, nullptr);
}
int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: vkrun script\n"); return 1; }
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &app;
    VkInstance inst; CHECK(vkCreateInstance(&ici, nullptr, &inst));
    uint32_t n = 16; VkPhysicalDevice pd[16]; vkEnumeratePhysicalDevices(inst, &n, pd);
    VkPhysicalDeviceProperties pp{}; int best = -1; const char * want = getenv("VKRUN_DEVICE");
    for (uint32_t i = 0; i < n; ++i) {
        VkPhysicalDeviceProperties c; vkGetPhysicalDeviceProperties(pd[i], &c); if (c.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU || (want && !strstr(c.deviceName, want))) { continue; }
        if (best < 0 || (c.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU && pp.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)) { best = i; pp = c; }
    }
    if (best < 0) { fprintf(stderr, want ? "no real GPU of that name\n" : "no real GPU, only a software renderer\n"); return 1; }
    phys = pd[best]; printf("device: %s\n", pp.deviceName); const double warm = getenv("VKRUN_WARM") ? atof(getenv("VKRUN_WARM")) : 300;
    float prio = 1; VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; qi.queueCount = 1; qi.pQueuePriorities = &prio; // family 0
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES}; f12.shaderFloat16 = f12.shaderInt8 = f12.storageBuffer8BitAccess = VK_TRUE;
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES}; f11.storageBuffer16BitAccess = VK_TRUE; f11.pNext = &f12;
    VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; di.pNext = &f11; di.queueCreateInfoCount = 1; di.pQueueCreateInfos = &qi;
    CHECK(vkCreateDevice(phys, &di, nullptr, &dev)); vkGetDeviceQueue(dev, 0, 0, &q);
    VkCommandPoolCreateInfo ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT; VkCommandPool cp; CHECK(vkCreateCommandPool(dev, &ci, nullptr, &cp));
    VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; ca.commandPool = cp; ca.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; ca.commandBufferCount = 1; CHECK(vkAllocateCommandBuffers(dev, &ca, &cb));
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 16384}; VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dp.maxSets = 2048; dp.poolSizeCount = 1; dp.pPoolSizes = &ps; VkDescriptorPool pool; CHECK(vkCreateDescriptorPool(dev, &dp, nullptr, &pool));
    VkQueryPoolCreateInfo qp{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO}; qp.queryType = VK_QUERY_TYPE_TIMESTAMP; qp.queryCount = 512; VkQueryPool qpool; CHECK(vkCreateQueryPool(dev, &qp, nullptr, &qpool));
    std::map<std::string, Buf> bufs; std::map<std::string, Pipe> pipes; std::vector<Pass> passes; std::vector<std::string> names;
    std::ifstream in(argv[1]);
    for (std::string line; std::getline(in, line); ) {
        std::istringstream s(line); std::string op, name; s >> op >> name;
        if (op == "buf") {
            size_t bytes; std::string file; s >> bytes >> file; std::vector<char> d; if (!file.empty()) { d = slurp(file); bytes = std::max(bytes, d.size()); }
            if (bytes > pp.limits.maxStorageBufferRange) { fprintf(stderr, "%s is larger than the device allows\n", name.c_str()); return 1; }
            if (bufs.count(name)) { fprintf(stderr, "buffer %s twice\n", name.c_str()); return 1; } bufs[name] = make(bytes, d);
        } else if (op == "pass") {
            std::string x, list; Pass p{}; s >> x >> p.y >> p.z >> list;
            if (x[0] == '@') { p.ind = bufs.at(x.substr(1)).b; } else { p.x = std::stoul(x); }
            std::vector<VkDescriptorBufferInfo> bi; std::istringstream ls(list);
            for (std::string b; std::getline(ls, b, ','); ) { if (!bufs.count(b)) { fprintf(stderr, "no buffer %s\n", b.c_str()); return 1; } bi.push_back({bufs[b].b, 0, VK_WHOLE_SIZE}); }
            for (std::string a; s >> a; ) { uint32_t u; if (a[0] == 'f') { float f = std::stof(a.substr(2)); memcpy(&u, &f, 4); } else { u = std::stoul(a.substr(2)); } p.push.push_back(u); }
            const std::string key = name + "/" + std::to_string(bi.size());
            if (!pipes.count(key)) {
                Pipe k; std::vector<VkDescriptorSetLayoutBinding> lb; for (uint32_t i = 0; i < bi.size(); ++i) { lb.push_back({i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}); }
                VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; dl.bindingCount = lb.size(); dl.pBindings = lb.data(); CHECK(vkCreateDescriptorSetLayout(dev, &dl, nullptr, &k.d));
                VkPushConstantRange pr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 64}; VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; pl.setLayoutCount = 1; pl.pSetLayouts = &k.d; pl.pushConstantRangeCount = 1; pl.pPushConstantRanges = &pr; CHECK(vkCreatePipelineLayout(dev, &pl, nullptr, &k.l));
                auto code = slurp(name + ".spv"); VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; sm.codeSize = code.size(); sm.pCode = (const uint32_t *) code.data(); VkShaderModule mod; CHECK(vkCreateShaderModule(dev, &sm, nullptr, &mod));
                VkComputePipelineCreateInfo pc{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO}; pc.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, mod, "main", nullptr}; pc.layout = k.l; CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pc, nullptr, &k.p)); pipes[key] = k;
            }
            p.pipe = pipes[key]; VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; da.descriptorPool = pool; da.descriptorSetCount = 1; da.pSetLayouts = &p.pipe.d; CHECK(vkAllocateDescriptorSets(dev, &da, &p.set));
            std::vector<VkWriteDescriptorSet> w; for (uint32_t i = 0; i < bi.size(); ++i) { VkWriteDescriptorSet x{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}; x.dstSet = p.set; x.dstBinding = i; x.descriptorCount = 1; x.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; x.pBufferInfo = &bi[i]; w.push_back(x); }
            vkUpdateDescriptorSets(dev, w.size(), w.data(), 0, nullptr); passes.push_back(p); names.push_back(name);
        } else if (op == "run") {
            int reps; s >> reps; const size_t np = passes.size(); std::vector<double> tot; std::vector<std::vector<double>> each(np);
            if (np + 1 > 512) { fprintf(stderr, "too many passes\n"); return 1; }
            const auto t0 = std::chrono::steady_clock::now(); auto ms = [&] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); };
            for (int r = -1; r < reps; ++r) {                     // first warm up, so that the card has raised its clocks
                VkCommandBufferBeginInfo b{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; CHECK(vkBeginCommandBuffer(cb, &b)); vkCmdResetQueryPool(cb, qpool, 0, np + 1); vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, 0);
                for (size_t i = 0; i < np; ++i) {
                    auto & p = passes[i]; vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe.p); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipe.l, 0, 1, &p.set, 0, nullptr);
                    if (!p.push.empty()) { vkCmdPushConstants(cb, p.pipe.l, VK_SHADER_STAGE_COMPUTE_BIT, 0, p.push.size()*4, p.push.data()); }
                    if (p.ind) { vkCmdDispatchIndirect(cb, p.ind, 0); } else { vkCmdDispatch(cb, p.x, p.y, p.z); }
                    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER}; mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_HOST_READ_BIT;
                    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
                    vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qpool, i + 1);
                }
                CHECK(vkEndCommandBuffer(cb)); VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cb; CHECK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE)); CHECK(vkQueueWaitIdle(q));
                std::vector<uint64_t> t(np + 1); CHECK(vkGetQueryPoolResults(dev, qpool, 0, np + 1, t.size()*8, t.data(), 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
                if (r < 0) { if (ms() < warm) { r = -2; } continue; }
                const double k = pp.limits.timestampPeriod*1e-6; tot.push_back((t[np] - t[0])*k); for (size_t i = 0; i < np; ++i) { each[i].push_back((t[i + 1] - t[i])*k); }
            }
            auto med = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size()/2]; };
            std::vector<double> st = tot; std::sort(st.begin(), st.end()); std::map<std::string, double> by; for (size_t i = 0; i < np; ++i) { by[names[i]] += med(each[i]); }
            printf("%-28s median %8.3f ms  p10 %8.3f  p90 %8.3f  |", name.c_str(), st[st.size()/2], st[st.size()/10], st[st.size()*9/10]); for (auto & [k, v] : by) { printf(" %s %.3f", k.c_str(), v); } printf("\n"); fflush(stdout);
            passes.clear(); names.clear();
        } else if (op == "out") { std::string f; s >> f; save(bufs.at(name), f); }
    }
}
