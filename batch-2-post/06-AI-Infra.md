# 06-AI-Infra

> 关注支撑大模型全生命周期的工程基础设施，涵盖训练框架、推理引擎、算子优化与编译器、集群调度、存储与数据加载、监控与可观测性六大子方向。
>
> 每个子方向按 🟢 初级 → 🟡 进阶 → 🔴 资深 三个梯度组织。

---

## 目录

1. [训练框架](#1-训练框架)
2. [推理引擎](#2-推理引擎)
3. [算子优化与编译器](#3-算子优化与编译器)
4. [集群调度与资源管理](#4-集群调度与资源管理)
5. [存储与数据加载](#5-存储与数据加载)
6. [网络与互联技术](#6-网络与互联技术)
7. [国产 AI 基础设施生态](#7-国产-ai-基础设施生态)

---

## 1. 训练框架

### 🟢 初级

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 1 | **Megatron-LM: Training Multi-Billion Parameter Models** | 📄+💻 | NVIDIA · 2019-2025 | <https://github.com/NVIDIA/Megatron-LM> | 🏆 TP+PP 并行的工业标准框架，LLaMA/Qwen/DeepSeek 等主流模型的训练基础 | EN |
| 2 | **DeepSpeed: Extreme-Scale Model Training for Everyone** | 📄+💻 | Microsoft · 2020-2025 | <https://github.com/microsoft/DeepSpeed> | 🏆 ZeRO + Offload 的完整实现，"不改模型代码"的易用哲学 | EN |
| 3 | **PyTorch FSDP / TorchTitan** | 📄+💻 | Meta · 2023-2025 | <https://github.com/pytorch/torchtitan> | 🏆 PyTorch 原生分布式训练栈，FSDP2+TP+PP+CP+Float8+SymmetricMemory 的一站式方案 | EN |

| 5 | **Colossal-AI** | 💻 | HPC-AI Tech · 2022-2025 | <https://github.com/hpcaitech/ColossalAI> | 国产通用分布式训练框架，支持自动并行搜索和异构训练 | 中文 |
| 6 | **MegaTrain: 单卡训练百亿参数** | 💻 | 社区开源 · 2026 | <https://github.com/Vincentwei1021/megatrain-guide-cn> | 参数放 CPU RAM + 双缓冲流水线，120B 模型 1×H200+1.5TB RAM 单卡训练 | 中文 |

### 🟡 进阶

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 1 | **HAI-LLM: DeepSeek 自研训练框架** | 📄 | DeepSeek-AI · 2024 | 参见 DeepSeek-V3 报告第 4 章 | 16-way PP + 64-way EP + ZeRO-1 DP，DualPipe 双向流水线+计算通信重叠 | EN |
| 2 | **Megatron-Core: Next-Generation Training Library** | 📘+💻 | NVIDIA · 2024-2025 | <https://github.com/NVIDIA/Megatron-LM/tree/main/megatron/core> | Megatron-LM 的核心库重构：模块化 TP/PP/DP/CP + 混合精度 + 分布式 Checkpoint | EN |
| 3 | **Designing Large Foundation Models for Efficient Training and Inference: A Survey** | 📄 | 2024 | <https://arxiv.org/abs/2409.01990> | 17 个主流框架的特性对比表，覆盖 TensorRT/DeepSpeed/vLLM/Megatron/TVM 等 | EN |
| 4 | **Accelerate / Axolotl / torchtune: 中小规模的训练方案** | 💻 | HuggingFace/社区 | 参见各仓库 | 研究原型和小团队的三大易用训练方案对比 | EN |

### 🔴 资深

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 1 | **MegaScale: 字节万卡训练框架** | 📄+💻 | 字节跳动 · NSDI 2024 | <https://arxiv.org/abs/2402.15627> | 🏆 10,000+ GPU 的全栈训练系统！3D 并行通信重叠+故障恢复+可视化诊断 | EN+中文 |
| 2 | **MegaScale-MoE** | 📄 | 字节跳动 · 2025 | <https://arxiv.org/abs/2505.11432> | 通信计算重叠的 compiler 级优化，单 chunk 内重叠（vs DualPipe 跨 chunk） | EN+中文 |
| 3 | **DualPipe 开源实现** | 💻 | DeepSeek · 2024 | <https://github.com/deepseek-ai/DualPipe> | 零气泡流水线并行的可复现代码 | EN+中文 |

---

## 2. 推理引擎

### 🟢 初级

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 1 | **vLLM: Easy, Fast, and Cheap LLM Serving with PagedAttention** | 📄+💻 | Kwon et al. · UC Berkeley · SOSP 2023 | <https://arxiv.org/abs/2309.06180> · <https://github.com/vllm-project/vllm> | 🏆 开源推理引擎的事实标准！PagedAttention 实现近乎零浪费的 KV Cache 管理 | EN |
| 2 | **SGLang: Efficient Execution of Structured LLM Programs** | 📄+💻 | LMSYS · 2024 | <https://arxiv.org/abs/2312.11504> · <https://github.com/sgl-project/sglang> | 🏆 高性能推理+结构化输出的新标杆！RadixAttention 前缀缓存+零开销 CPU 调度 | EN |
| 3 | **TensorRT-LLM** | 📘+💻 | NVIDIA · 2023-2025 | <https://github.com/NVIDIA/TensorRT-LLM> | NVIDIA 官方极致性能方案：图编译优化 + FP8/INT4 + In-flight Batching | EN |
| 4 | **vLLM / SGLang / TensorRT-LLM 综合对比** | ✍️ | 阿里云 · 2025 | <https://developer.aliyun.com/article/1686693> | 三大引擎的完整技术栈对比（前端/调度器/内存管理/计算内核/模型支持/硬件支持） | 中文 |
| 5 | **llama.cpp / Ollama** | 💻 | ggerganov / Ollama · 2023-2025 | <https://github.com/ggerganov/llama.cpp> · <https://ollama.com> | CPU/Mac/端侧推理的事实标准，量化+Metal/CUDA 后端 | EN |

### 🟡 进阶

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 1 | **A Survey of LLM Inference Systems** | 📄 | 2025 | <https://arxiv.org/abs/2506.21901> | 🏆 LLM 推理系统的全面综述！从算子→批处理→调度→内存管理的完整技术栈 | EN |
| 2 | **Taming the Titans: A Survey of Efficient LLM Inference Serving** | 📄 | INLG 2025 | <https://aclanthology.org/2025.inlg-main.32.pdf> | 从实例级到集群级的推理优化体系：PD 分离/请求调度/KV Cache/多路复用 | EN |
| 3 | **vLLM 增强插件 (EP并行/多节点/DeepEP)** | 📘 | vLLM 官方文档 · 2025 | <https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/> | MoE 专家并行的四种后端：AllGather/DeepEP High-Throughput/DeepEP Low-Latency/FlashInfer NVLink | 中文 |
| 4 | **Taming the Titans: A Survey of Efficient LLM Inference Serving** | 📄 | INLG 2025 | <https://aclanthology.org/2025.inlg-main.32.pdf> | 从实例级到集群级的推理优化体系：PD 分离/请求调度/KV Cache/多路复用 | EN |
| 5 | **使用 vLLM 和 SGLang 部署多机分布式推理** | 📘 | 阿里云 ACK · 2025 | <https://help.aliyun.com/zh/ack/cloud-native-ai-suite/user-guide/deploy-multi-machine-distributed-inference-services> | Qwen3-32B 的多机 TP=2 分布式推理实战指南 | 中文 |

### 🔴 资深

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 1 | **A Survey on Inference Engines for LLMs (25 Engines)** | 📄 | 2025 | <https://www.researchgate.net/publication/391461424> · <https://github.com/sihyeong/Awesome-LLM-Inference-Engine> | 25 个开源和商业推理引擎的系统评估：易用性/部署/通用性/可扩展性/吞吐/延迟六维度 | EN |
| 2 | **xLLM: 国产芯片推理引擎** | 📘+💻 | 国产开源 · 2025 | <https://xllm.readthedocs.io/zh-cn/latest/> | 🏆 面向国产芯片的企业级推理引擎！通信-计算-存储全链路优化+MoE 动态负载均衡+Chunked Prefill | 中文 |
| 3 | **PD 分离架构 + KV Cache 全局管理** | 📄 | 各团队 · 2024-2025 | 参见 vLLM/SGLang/Mooncake 相关论文 | Prefill-Decode 分离的最新技术：Mooncake/ServerlessLLM/Splitwise 等 | EN |

---

## 3. 算子优化与编译器

### 🟢 初级

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 1 | **CUDA C++ Programming Guide** | 📘 | NVIDIA · 持续更新 | <https://docs.nvidia.com/cuda/cuda-c-programming-guide/> | GPU 编程的基石：Thread/Warp/Block/Grid 层级 + Shared Memory + Tensor Core | EN |
| 2 | **Triton: Open-Source GPU Programming for Neural Networks** | 📄+💻 | Tillet et al. · OpenAI · 2019-2025 | <https://github.com/triton-lang/triton> | 🏆 用 Python 写 GPU Kernel！编译器自动处理 Tiling/共享内存/线程调度，门槛大幅降低 | EN |
| 3 | **FlashInfer: Kernel Library for LLM Serving** | 💻 | 社区 · 2024-2025 | <https://github.com/flashinfer-ai/flashinfer> | 高性能 Attention/GEMM/GEMV CUDA 内核库，vLLM 和 SGLang 的核心依赖 | EN |
| 4 | **FlashAttention 系列 (1/2/3)** | 📄+💻 | Dao et al. · 2022-2024 | FA1: <https://arxiv.org/abs/2205.14135> · FA2: <https://arxiv.org/abs/2307.08691> · FA3: <https://arxiv.org/abs/2407.08608> | 🏆 注意力算子的 CUDA Kernel 极致优化！Tiling+Recompute (FA1)→Warp Specialization (FA2)→TMA+FP8 (FA3)。GPU Kernel 优化的教科书级案例 | EN |

### 🟡 进阶

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 1 | **TVM / Apache TVM: End-to-End DL Compiler** | 📄+💻 | 陈天奇等 · 2018-2025 | <https://tvm.apache.org/> · <https://github.com/apache/tvm> | 🏆 深度学习编译器标杆！AutoTVM 自动调优+Relax IR+多硬件后端 | EN+中文 |
| 2 | **Triton-distributed: Compiler-Native Overlap** | 📄 | 2025 | <https://arxiv.org/abs/2504.19442> | Python 级别实现 AllGather+GEMM 和 GEMM+ReduceScatter 的通信计算重叠 | EN |
| 3 | **CUDA vs ROCm vs Triton vs TensorRT 编译器路径对比** | ✍️ | MarkTechPost · 2025 | <https://www.marktechpost.com/2025/09/14/software-frameworks-optimized-for-gpus-in-ai/> | 四大编译栈的编译器视角对比：算子调度/融合/精度/自动调优 | EN |
| 4 | **State of PyTorch Hardware Acceleration 2025** | ✍️ | tunguz · 2025 | <https://tunguz.github.io/PyTorch_Hardware_2025/> | 2025 年硬件加速全景：CUDA/ROCm/Triton/Apple Silicon/Google TPU 的成熟度评估 | EN |

### 🔴 资深

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 1 | **CUTLASS: CUDA Templates for Linear Algebra** | 💻 | NVIDIA · 2019-2025 | <https://github.com/NVIDIA/cutlass> | 🏆 矩阵乘法模板库的极致参考！Epilogue Fusion + Persistent Kernel + Ping-Pong SM | EN |
| 2 | **torch.compile / TorchInductor / Dynamo** | 📘+💻 | Meta/PyTorch · 2023-2025 | <https://pytorch.org/docs/stable/torch.compiler.html> | PyTorch 2.0 的 JIT 编译栈：Dynamo 捕获图→Inductor 后端（Triton/C++/OpenAI Triton）→代码生成 | EN |
| 3 | **XLA (Accelerated Linear Algebra)** | 📘+💻 | Google · 2017-2025 | <https://github.com/openxla/xla> | Google 的 HLO 级编译器，JAX/PyTorch/XLA 的后端 | EN |

---

## 4. 集群调度与资源管理

### 🟢 初级

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 1 | **Kubernetes (K8s) for ML Workloads** | 📘 | CNCF · 持续更新 | <https://kubernetes.io/> | AI 集群编排的事实标准：GPU 调度/拓扑感知/弹性扩缩容 | EN |
| 2 | **Slurm for HPC/AI Clusters** | 📘 | SchedMD · 持续更新 | <https://slurm.schedmd.com/> | HPC 集群的经典作业调度器，多数 AI 超算仍在使用 | EN |
| 3 | **Ray: A Distributed Framework for Emerging AI Applications** | 📄+💻 | UC Berkeley · 2018-2025 | <https://github.com/ray-project/ray> | 分布式 AI 应用的统一框架：Ray Core + Ray Train + Ray Serve + Ray Data | EN |

### 🟡 进阶

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 1 | **KServe: Kubernetes Model Serving** | 💻 | KServe 社区 · 2024-2025 | <https://github.com/kserve/kserve> | K8s 原生的模型服务：InferenceService CRD + vLLM/TGI/TRT-LLM Runtime | EN |
| 2 | **SkyPilot: Intercloud ML Orchestration** | 💻 | UC Berkeley · 2024-2025 | <https://github.com/skypilot-org/skypilot> | 跨云自动选最优 spot 实例，一键启动分布式训练/推理 | EN |
| 3 | **大模型推理服务化部署方案** | 📘 | 阿里云 · 2025 | <https://help.aliyun.com/zh/cap/user-guide/custom-model-deployment> | FunModel 的 vLLM/SGLang 一键部署教程 | 中文 |

### 🔴 资深

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 1 | **MegaScale 故障恢复与集群诊断** | 📄 | 字节跳动 · NSDI 2024 | <https://arxiv.org/abs/2402.15627> | 万卡集群的故障检测+自动恢复+3D 并行可视化诊断工具 | EN |
| 2 | **DeepSeek-V3 集群调度实践** | 📄 | DeepSeek-AI · 2024 | <https://arxiv.org/abs/2412.19437> | 2048×H800 的 16PP+64EP+ZeRO-1 DP 组合调度策略 | EN |

---

## 5. 存储与数据加载

### 🟢 初级

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 1 | **PyTorch DataLoader / DataPipes** | 📘 | PyTorch · 持续更新 | <https://pytorch.org/docs/stable/data.html> | 数据加载的基础设施：多进程预取/Shuffle/Pin Memory | EN |
| 2 | **WebDataset / MosaicML Streaming** | 💻 | 社区/MosaicML · 2023-2025 | 参见各仓库 | 大规模数据流式加载的两大开源方案 | EN |

### 🟡 进阶

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 1 | **3FS: DeepSeek 的 Fire-Flyer File System** | 📄+💻 | DeepSeek · 2025 | <https://github.com/deepseek-ai/3FS> | 🏆 180+ 存储节点+500+ SSD+RDMA！数据准备/Checkpoint/KVCache 三合一的统一存储 | EN+中文 |
| 2 | **Distributed Checkpointing (DCP)** | 📘 | PyTorch · 2024-2025 | <https://pytorch.org/docs/stable/distributed.checkpoint.html> | 异步 Checkpoint：DTensor 格式+5-15× 开销降低 | EN |

### 🔴 资深

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 1 | **MegaScale 数据加载优化** | 📄 | 字节跳动 · NSDI 2024 | <https://arxiv.org/abs/2402.15627> | All-Gather 预取与数据加载重叠，隐藏首个通信操作 | EN |
| 2 | **大规模 Checkpoint 系统的容错设计** | 📄 | 各团队 · 2024-2025 | 参见 MegaScale/TorchTitan 论文 | 异步 Checkpoint + 分布式 Checkpoint + 优雅降级恢复 | EN |

---

## 6. 网络与互联技术

### 🟢 初级

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 1 | **NVLink、InfiniBand、ROCE、DDC 集群网络技术分析** | ✍️ | 博客园 · 2025 | <https://www.cnblogs.com/wujianming-110117/p/18993606> | 🏆 中文社区最系统的 GPU 网络科普！NVLink/IB/RoCE/DDC 四大技术全解+选型分析 | 中文 |
| 2 | **NVLink 与纵向扩展网络：当 800G 以太网不够用时** | ✍️ | introl · 2026 | <https://introl.com/zh/blog/nvlink-scale-up-networking-gpu-interconnect-infrastructure-2025> | Scale-up (NVLink/NVSwitch/NVL72) vs Scale-out (IB/RoCE) 的清晰区分和带宽对比 | 中文 |
| 3 | **Survey of Intra-Node GPU Interconnection in Scale-Up Network** | 📄 | MDPI · 2025 | <https://www.mdpi.com/1999-5903/17/12/537> | NVLink/NVSwitch/PCIe/CXL/UALink/SUE/OISA 等全部 Scale-up 技术的系统综述 | EN |
| 4 | **InfiniBand 在 AI 训练中的性能调优实战指南** | ✍️ | AI-HPC 联盟 · 2025 | <https://ai-hpc.org/guide/03-network/infiniband-performance-tuning-ai> | 🏆 生产级 IB 调优方法论！NUMA/GDR/NCCL/拓扑优化全链路，集群线性扩展效率从 58%→91% | 中文 |
| 5 | **Survey of Intra-Node GPU Interconnection in Scale-Up Network** | 📄 | MDPI · 2025 | <https://www.mdpi.com/1999-5903/17/12/537> | NVLink/NVSwitch/PCIe/CXL/UALink/SUE/OISA 等全部 Scale-up 技术的系统综述 | EN |
| 6 | **AI-fundermentals: InfiniBand 网络理论** | 📘 | GitHub · 2025 | <https://github.com/ForceInjection/AI-fundermentals> | Fat-Tree/Torus/Dragonfly 拓扑+RDMA 协议栈+虚拟通道 QS 的中文详解 | 中文 |

### 🟡 进阶

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 1 | **RDMA over Ethernet for Distributed AI Training at Meta Scale** | 📄 | Meta · SIGCOMM 2024 | <https://cs.stanford.edu/~keithw/sigcomm2024/sigcomm24-final246-acmpaginated.pdf> | 🏆 Meta 的 RoCEv2 万卡集群实战！GPUDirect+NCCL+DSCP-based PFC+Rail-optimized 拓扑的完整方案 | EN |
| 2 | **RoCE networks for distributed AI training at scale (Meta Engineering Blog)** | ✍️ | Meta · 2024 | <https://engineering.fb.com/2024/08/05/data-center-engineering/roce-network-distributed-ai-training-at-scale/> | Meta 官方博客解读：为什么选择 RoCEv2 而非 InfiniBand？两阶段 Clos 拓扑+AI Zone 设计 | EN |
| 3 | **GPU-to-GPU Communication: Interconnect Diversity** | 📄 | SC 2024 | <https://atlarge-research.com/pdfs/sc24-gpu-gpu-interconnect.pdf> | 多代 GPU 互联的系统性基准测试：NVLink 3.0/PCIe Gen4/IB HDR/Dragonfly+ 的延迟和带宽实测 | EN |
| 4 | **NCCL: Optimized Inter-GPU Communication** | 📘+💻 | NVIDIA · 持续更新 | <https://github.com/NVIDIA/nccl> | GPU 集合通信的事实标准：AllReduce/AllGather/ReduceScatter 的 Ring/Tree/CollNet 算法 | EN |
| 5 | **GPU-Initiated Networking for NCCL (GIN)** | 📄 | NVIDIA · 2025 | <https://arxiv.org/abs/2511.15076> | NCCL 2.28 的新特性！GPU 自主发起 RDMA 通信，无需 CPU 参与，DeepEP 集成实测 | EN |
| 6 | **FuseLink: NVLink-Based Multi-NIC Communication** | 📄 | OSDI 2025 | <https://www.usenix.org/system/files/osdi25-ren.pdf> | 利用 NVLink 绕过 PCIe 瓶颈实现多 NIC 聚合通信，GPU 间通信带宽达 212GBps | EN |
| 7 | **ACG: InfiniBand vs RoCE 技术对比白皮书** | 📘 | Juniper · 2024 | <https://www.juniper.net/content/dam/www/assets/white-papers/us/en/2024/juniper-artificial-intelligence-data-center-comparison-of-infiniband-and-rdma-over-converged-ethernet.pdf> | IB vs RoCE 的完整对比：性能/成本/生态/运维四维度，含 DGX H100 的标准配置方案 | EN |

### 🔴 资深

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 1 | **字节跳动 EthLink: GPU Scale-up 互联技术白皮书** | 📘 | 字节跳动 · 2025 | <https://developer.volcengine.com/resource/7498288105493889051> | 🏆 字节自研的下一代 Scale-up 网络！RDMA+Load/Store 双语义原生支持，对标 NVLink 的国产方案 | 中文 |
| 2 | **字节 EthLink vs UALink vs SUE：Scale-up 三大流派对比** | ✍️ | 腾讯云 · 2025 | <https://cloud.tencent.com/developer/article/2606053> | 🏆 中文社区最深入的 Scale-up 技术对比！NVLink/EthLink/UALink/SUE 四大方案的全面分析 | 中文 |
| 3 | **超节点技术体系白皮书：以太全对等互联方案** | 📘 | 上海人工智能实验室 · DeepLink · 2025 | <https://deeplink-org.github.io/superpod-whitepaper/04-reference-designs/standard-ether/> | ETH-X/CLink/SUE/ESUN 等国产 Scale-up 方案的完整对比，含 TCO 分析（以太方案成本为 NVLink 的 1/3.5-1/5） | 中文 |
| 4 | **Prospecting for Performance: Data Center Networking in 2025** | 📘 | AvidThink · 2025 | <https://arrcus-admin.prod.unomena.io/media/documents/AvidThnik_NGI_2025_DataCenter_Networking_AI_Cloud.pdf> | 2025 年数据中心网络全景：RDMA 收入从 $6.9B→$22.5B，UEC 1.0 标准的完整技术栈 | EN |
| 5 | **Survey on Topology of High-Performance Interconnection Networks** | 📄 | SciOpen · 2026 | <https://www.sciopen.com/article/10.11887/j.issn.1001-2486.25110046> | 高性能互联网络拓扑设计的数学综述：Cost-Optimal/Fat-Tree/DragonFly+/Torus 的统一分析框架 | EN |

---

## 7. 国产 AI 基础设施生态

### 🟢 初级

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 1 | **华为昇腾 CANN + MindSpore** | 📘 | 华为 · 持续更新 | <https://www.hiascend.com/> | 🏆 国产 AI 基础设施的完整软件栈：CANN 异构计算架构+MindSpore AI 框架 | 中文 |
| 2 | **vLLM Ascend 插件** | 💻 | vLLM 社区+华为 · 2025 | <https://github.com/vllm-project/vllm-ascend> | 🏆 vLLM 官方支持的华为昇腾 NPU 后端！v0.11.0 支持大 EP 并行 | EN+中文 |
| 3 | **SGLang 昇腾适配** | 💻 | 华为 · 2025 | <https://www.hiascend.com/developer/inference> | 昇腾推理生态：vLLM/SGLang/MindIE 三引擎全覆盖 | 中文 |

### 🟡 进阶

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 1 | **MindIE 昇腾推理引擎** | 📘 | 华为 · 2024-2025 | <https://www.hiascend.com/developer/inference> | 昇腾自研推理引擎：Motor+LLM+SD+Turbo 四件套，128K 长序列+多维混合并行 | 中文 |
| 2 | **MindSpeed RL / MindSpeed** | 💻 | 华为 · 2024-2025 | <https://github.com/Ascend/MindSpeed> | 昇腾的 Megatron 适配+强化学习加速，已支持 GRPO/RLHF | 中文 |
| 3 | **GPU Scale-up 互联技术白皮书** | 📘 | 字节跳动 · 2025 | 参见 EthLink 白皮书 | 字节跳动的 EthLink 方案：RDMA+Load/Store 双语义 + 智能选择 | 中文 |

### 🔴 资深

| # | 名称 | 类型 | 来源 | 链接 | 推荐理由 | 语言 |
|---|------|------|------|------|----------|------|
| 1 | **DeepSeek-V3 硬件-模型协同设计** | 📄 | 2025 | <https://arxiv.org/abs/2505.09343> | 🏆 H800 的硬件瓶颈分析+Multi-Plane 网络拓扑+Node-Limited Routing+FP8 全流程 | EN+中文 |

| 3 | **阿里云/火山方舟/百度千帆/腾讯 TI-ONE 企业级 ML 平台** | 📘 | 各厂商 · 2025 | 参见各产品文档 | 国产云厂商的 AI 基础设施产品矩阵对比 | 中文 |
