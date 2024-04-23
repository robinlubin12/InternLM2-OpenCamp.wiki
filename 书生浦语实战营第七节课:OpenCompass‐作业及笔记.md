大模型开源开放评测体系 “司南” (OpenCompass2.0)，用于为大语言模型、多模态模型等提供一站式评测服务。基模选择非常重要，掌握一个评测模型就很重要。

![image](https://github.com/robinlubin12/InternLM2-OpenCamp/assets/158536886/6846a349-1aa3-4711-98a5-57bd7c1ae9fa)
配置、推理和评估（涉及标准、效率、对比参数等）、可视化（可读性）
![image](https://github.com/robinlubin12/InternLM2-OpenCamp/assets/158536886/40d75e6e-d3e1-45c6-9a86-806d35ed5838)

“司南” (OpenCompass2.0)的基础步骤：
## 环境安装
git clone -b 0.2.4 https://github.com/open-compass/opencompass
pip install protobuf
遇到错误mkl-service + Intel(R) MKL MKL_THREADING_LAYER=INTEL is incompatible with libgomp.so.1 ... 解决方案：
export MKL_SERVICE_FORCE_INTEL=1
#或
export MKL_THREADING_LAYER=GNU

# 基础作业
使用 OpenCompass 评测 internlm2-chat-1_8b 模型在 C-Eval 数据集上的性能
