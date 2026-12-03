# 七数据集多模型批量实验

本包独立安装，不覆盖旧 lab.py 或旧结果。数据为本会话固定的 SEC、AmbigDocs、OpinionQA、Retail、USC、SF311、NYC311 各200题；NASA/TAT-QA不包含。

## 使用
打开包里的 RUN_COLAB.ipynb，按顺序运行。也可在当前Colab中按回答里的三个单元运行。
Colab Secrets 设置 OPENAI_API_KEY、GEMINI_API_KEY、ANTHROPIC_API_KEY、DEEPSEEK_API_KEY，并允许Notebook访问。没有密钥的服务会跳过，状态文件明确列出，不算完成。无需重复上传JSONL。

默认模型：GPT-4.1-mini、GPT-5-mini、Gemini3.1/3.5 Flash-Lite、Claude Haiku4.5/5.5、Sonnet5运行七数据集；DeepSeek仅补NYC311，因为你确认其他六个已有旧实验。请求ID严格为deepseek-v4-flash，无自动替换。
**DeepSeek官方目前把此旧ID路由到V4.1 Flash，不能保证与历史V4是同一后端。** 新结果保存requested ID与actual_model。若需要同一当前后端完整七数据集对比，把models.json该模型datasets改为七数据集并选择新实验目录；不要把历史V4直接标成当前V4.1。

GPT-4o-mini与Qwen旧结果不重跑，此包尚不自动补它们的NYC311；可在models.json添加OpenAI兼容配置。不要把未运行项标完成。

## 行为和配置
- 模型列表API先验证ID，不自动升级或替换模型。deepseek旧别名明确允许尝试；返回400/401/403/404或连续3次API错误时暂停该模型并继续其他模型。
- GPT-4.1-mini从 BASE/runs/{dataset}_full_gpt-4.1-mini/predictions.jsonl 导入成功记录，逐条核对context/prompt/gold/max_tokens/temperature；pilot不当作full直接导入。旧文件从不写入。
- 新结果断点续跑：HTTP成功记录（包括非法JSON和答错）不重复调用。API失败可以重试，所有尝试保留。代码/数据/配置变化会拒绝向同目录追加。
- 单进程、每模型顺序运行，并发1，与旧实验更接近。总量较大，可能跨Colab会话；断线后重新运行即可。不保证一次Colab会话跑完。
- 不使用JSON schema强制输出或自动修复，避免改变旧prompt条件。答案错不触发重跑。
- GPT-5-mini省略不支持的temperature，reasoning_effort=minimal；Haiku5.5和Sonnet5省略temperature；Gemini保留服务默认thinking设置；DeepSeek新补测禁用thinking。各配置保存，不能把不同推理配置下延迟说成严格同计算预算比较。
- 返回模型标识缺失会明确为not_recorded，不猜测快照。延迟为客户端单次请求耗时，包含网络和服务端时间，不是纯推理时间。tokens保留原始provider_usage，Gemini输出合计包含thought tokens。
- 不填造成本：本版本输出tokens，不自动输出美元费用。缓存/推理计费需按真实usage及当时价格另算。

## 输出
BASE/multimodel_v1/模型/数据集/predictions.jsonl：逐条原始回答、解析、原评分、模型、tokens、耗时。
BASE/model_status.json：缺密钥/模型ID不支持/错误/完成。
BASE/multimodel_summary/completion.csv：各模型数据集实际完成数，不能只看脚本退出。
metrics_all.csv：paper与supplemental_v1两套指标及p50/p95延迟、tokens。
predictions_scored.jsonl：原始与修订评分并列。
failure_examples_all.jsonl：所有失败类别候选（同一条可有多类）。这是规则分类素材，不是已经人工核实的语义错误结论。
hinted_vs_open.csv：同题hinted/open比较，共同答案覆盖率以及hinted条件答案准确率；不是纯单因素消融，因为prompt/schema均不同。

Retail修订仅增加by year-sheet的严格年份区间标签匹配。NYC沿用geography v2的borough匹配，不能当作完整地点语义验证。两个修订都不覆盖paper分数。NYC原始metadata保留，不能据此声称做过人工审核。当前原输入scope遗漏问题仍需报告/审查；本批保持已有试跑输入，不自行用gold补充上下文。

## 尚未完成的独立实验
此包不是“所有论文任务已完成”：真正上下文scalability需要1k/5k/20k真实源表及各规模重新计算的gold，不能复制表行模拟。并发scalability需要另设隔离实验，不能用这批并发1的日志冒充。原版lab.py --scale入口仍包含，待真实规模输入准备好使用。

离线测试：python test_offline.py。验证接口映射、tokens、Retail评分回归、1400题格式、续跑和配置变更保护；未使用你的API密钥做真实付费验证。上线首批请求失败会停该模型；不承诺所有账户都有这些模型访问权限。

## API参考
https://ai.google.dev/api/generate-content
https://platform.claude.com/docs/en/api/messages/create
https://api-docs.deepseek.com/updates/
https://api-docs.deepseek.com/guides/thinking_mode/
