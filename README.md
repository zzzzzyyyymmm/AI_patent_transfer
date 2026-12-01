# 中国 AI 专利转让网络：修订版

2011—2024全量原始记录经严格清洗得到109,960个事件。以当期记录统一主体类型，历史技术标签使用阶段开始前五年；建立2016—2018、2019—2021和2022—2024有向二元网络。三个阶段节点数分别为12,218、23,716、36,658，边数分别为7,226、14,804、23,089。

三阶段Model0—Model3的加权伪似然数值检查未检出分离；Model3系数仅供探索。两种提议方法的联合网络模拟均未通过混合诊断，因此没有可用于论文显著性结论的正式标准误、置信区间或p值。最大似然试算也未收敛；模拟拟合包络仅供诊断。节点集由当期转让参与者构成，风险集与网络生成空间仍需协调。

结果详见 [三阶段重跑报告](reports/三阶段重跑报告.md) 和 [正式推断与网络拟合诊断报告](reports/inference/正式推断与网络拟合诊断报告.md)。旧 results 目录为历史版本，不可与修订结果混用。

## 运行

Python依赖见 `requirements-tested.txt`。需要原始年度数据、完整清洗输出和分类表；本次不提交新的原始数据、逐网络模拟、缓存和本机R库。仓库已有的旧清洗数据只覆盖2011—2016，不能替代本轮2011—2024输入。完整推断还需R、ergm、network、coda、jsonlite及安装 `inference/aicov`；推断脚本依赖本地生成的 `results/main_observed` 和 `results/inference` 中间文件。运行前需调整原始数据路径及Python环境。

```bash
python3 -m pip install -r requirements-tested.txt
python3 fit_ai_transfer_ergm.py --input-dir data/cleaned_2011_2024 --output-dir results/main_observed --risk-set observed
R CMD INSTALL --library=R_library inference/aicov
python3 inference/run_inference.py
```

重新运行网络模拟计算量较大；具体参数和限制见诊断报告。旧仓库内历史数据和结果保留用于追溯，不能用于冒充本次重估。
