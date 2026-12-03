# DataAmbigBench 中断续跑修复包

在旧 batch.py 已停止后使用。旧结果不覆盖；新结果写 BASE/recovery_v2。

在原 Colab 上传本 ZIP，按 RUN_RESUME_COLAB.ipynb 的三个单元运行。也可直接使用聊天中的三个单元。无需重新上传数据或已有结果。

本包保留七个数据集、原模型 ID、生成参数、原 prompt 和原始评分。NASA/TAT-QA 不在这批中。DeepSeek 保持 deepseek-v4-flash，配置仍只补 NYC311；其余旧结果不在此包重跑。模型列表中不可用的模型报告 blocked，不擅自替换。模型表沿用旧 models.json，不增加新模型。

复用检查包含 dataset hash、模型请求体/接口、每条 prompt/context/gold/参数。旧目录必须存在，否则停止，防止误跑全量。成功请求即使输出非法 JSON 或截断也不重跑。策略拒绝保留为失败/零分并继续其他题，不修改问题规避拒绝。网络/429/5xx 有限重试；认证、额度耗尽等错误暂停相关模型。

不同服务商并行，同一服务商模型顺序运行。默认 OpenAI/Anthropic 各4并发、DeepSeek2、Gemini1。请求上限分别60/60/60/12 RPM；真实账户可能更低，仍以服务返回限额为准。Gemini12 RPM源于本次用户日志15 RPM，不能保证绕过每天或token额度。不会启用付费账户或改变账户额度。

停止：点击运行单元停止，等待子进程保存当前请求后退出。不要同时启动另一个 notebook 的同一任务。文件锁只用于当前运行环境，不承诺跨虚拟机互斥。

输出：
- recovery_v2/plan.csv：复用与待补数量。
- recovery_v2/progress.json：每30秒进度。
- recovery_v2/model_status.json：模型状态。
- recovery_v2/multimodel_v1/<模型>/<数据集>/predictions.jsonl：逐条输出。
- 同目录 attempts.jsonl：新请求逐次尝试、错误、用量、退避。
- recovery_v2/multimodel_summary/completion.csv：handled、http_ok、pending、拒绝数。
- metrics_all.csv：paper 与 supplemental_v1 分开；数据未完成为暂定结果。
- latency_by_execution.csv：旧串行、新并发分开；不混成同一 latency 实验。
- failure_examples_all.jsonl：可用于后续失败分析。
- hinted_vs_open.csv：原提示设置比较。

主实验并发提升完成速度，不替代固定批次、固定并发级别的 scalability 实验。新 latency 包含实际网络条件，不能当成纯模型推理速度。总成本需结合服务商账单；未返回usage的尝试无法从日志推算精确费用。

验证：10项离线测试通过；用户上传的五个模型快照可复用17519条，第二次准备未新增重复记录；GPT4.1七数据集8166条全复用，GPT5的一条策略拒绝保留。旧快照不是停止时最终进度，运行时以当前Drive文件为准。未使用真实API做付费验证。
