# 项目代码与 profiling 入口

输入为代码目录和原始 Ascend profiling 目录，不要求已有算子表。首次运行只读解析，不导入项目、不分配张量、不启动训练或设备任务：

扫描解释器需要支持项目源码语法。`source_parse_errors` 非空时先核对解释器版本；可使用现有兼容解释器复跑，原失败记录保留，不能将解析失败的源码视为没有调用。

```bash
python3 scripts/discover_project.py --code /path/to/model-code \
  --profile /path/to/ASCEND_PROFILER_OUTPUT --out /path/to/new-inventory
```

输出包括调用与签名清单、输入条件、源码引用、缺失参数、用例草案及可检索 HTML。dispatcher 名与 Python API 别名分别保留；源码引用属于候选证据，不能直接证明某一动态调用使用该行参数。裸 CANN、Triton、运行时事件不计为 Torch API。

设备尚不可用时，固定转换器生成同一报告格式的五专项待测表，不需要临时编写汇总脚本：

```bash
python3 scripts/report_inventory.py /path/to/new-inventory/inventory.json \
  --out /path/to/new-pending-report
```

此表全部为 `NOT_RUN`，包含 API 的签名数与准备情况；原始 shape/dtype 仍见逐签名清单。它不是设备测试结果。

Agent 的工作集中在以下绑定项：确认公开调用或 overload，补齐标量／列表属性、TensorList 成员、布局及状态语义，选择参考实现，附源码位置或采集证据。profile 的 shape、dtype 原样保留；无法从代码确定的实际值列为待采集，不采用默认值填充。`model_shape` 与实际张量 `model_dump` 分开统计。

## 冻结与执行

`torch_case_runner.py` 提供明确绑定用例的参数检查、CPU 冻结输入、独立执行端重放和逐叶结果导出。命令及结构以该脚本 `--help` 为准。前后向用例显式指定可微输入和冻结上游梯度；Golden 在调用前转换输入 dtype。超出容量限制的原 shape 保留为未运行，不缩小后计为覆盖。

以下为字段示例，实际 shape、dtype 和属性取自本轮绑定记录。`inputs[].binding` 默认为 `positional`；设为 `keyword` 时使用 `name` 传参。`attrs` 为其他关键字参数，`reference_operator` 可指定有依据的参考组合调用入口。

```json
{
  "cases": [{
    "case_id": "sigmoid-bf16-12",
    "operator": "aten::sigmoid",
    "api_type": "floating",
    "phase": "forward_backward",
    "source_kind": "model_shape",
    "missing_parameters": [],
    "attrs": {},
    "inputs": [{
      "name": "input", "dtype": "bfloat16", "shape": [12],
      "requires_grad": true,
      "generator": {"distribution": "normal", "seed": 20261212}
    }],
    "upstream": [{
      "name": "grad_output", "dtype": "bfloat16", "shape": [12],
      "generator": {"distribution": "ones", "seed": 20261213}
    }]
  }]
}
```

```bash
python3 scripts/torch_case_runner.py validate /path/to/bound-cases.json
python3 scripts/torch_case_runner.py prepare /path/to/bound-cases.json --out /path/to/new-fixtures
python3 scripts/torch_case_runner.py execute /path/to/new-fixtures/manifest.json \
  --case-id sigmoid-bf16-12 --role golden --device cpu --out /path/to/new-cpu-golden
# preflight argv 指向目标端已部署的授权、租约及训练占用检查器。
python3 scripts/torch_case_runner.py execute /path/to/new-fixtures/manifest.json \
  --case-id sigmoid-bf16-12 --role candidate --device npu:0 \
  --preflight-json '["/path/to/approved-idle-checker","--device","npu:0"]' \
  --out /path/to/new-npu-output
```

每个执行端读取同一份 `manifest.json` 和冻结 `.pt`，输出使用新目录。`--role peer --device cuda:0` 用于同精度 GPU 对照，同样需要 preflight。`execute` 生成 `execution.json` 和 `outputs.pt`；JSON 中每个输出或梯度叶子具有 `output_name/dtype/shape/values`，非有限值以 `NaN/Infinity/-Infinity` 字符串表示，复数为 real/imag 对象。未参与梯度的可微输入在 `none_input_gradients` 中登记。

采集草案中的 `NEEDS_BINDING` 和非空 `missing_parameters` 均阻止执行。`MODEL_SHAPE_READY` 只表示可构造的几何与调用范围；执行前仍需登记生成分布、种子及适用输入域。非计算类和整数类填写相应 `api_type`，Golden 保持原 dtype。当前执行器不自动恢复非连续布局、跨输入别名、异步和分布式状态，此类调用使用专项适配器。

GPU/NPU 执行需要实际运行的 preflight 命令检查授权和占用；训练占用时停止。脚本只运行已绑定调用，不启动训练、不申请资源、不安装或更换计算栈。其输出明确标记 `execution_engine=torch`，不能填作 ATK 已执行。

ATK 任务继续使用 [ATK 适配与复现](atk.md)，将已校准的命令接入 [冻结执行计划](execution.md)。当前通用框架执行器不是 ATK 原生 case/node/plugin 的自动转换器；目标环境缺少适配时在报告列出，禁止用框架结果替代 ATK 执行证据。

## 数值计算与报告

三端由上述执行器完成后，可直接连接初判与固定报告，不需要 Agent 重写汇总脚本：

```bash
python3 scripts/assess_executions.py --candidate /path/to/npu/execution.json \
  --peer /path/to/gpu/execution.json --golden /path/to/cpu/execution.json \
  --level L1 --out /path/to/new-assessment
```

此入口核对完成状态、角色、冻结输入标识、原始输出文件哈希及逐叶结构，输出 `bundle.json` 和 `report/`。适用范围为下述浮点初判，正式状态仍等待覆盖证据。

```bash
python3 scripts/precision_engine.py /path/to/three-role-output.json \
  --out /path/to/new-assessment.json
```

计算器对支持的实数浮点 dtype 计算正常值域三项比值、小值计数和非有限值分支，附三方诊断。逐叶输入包含实际 dtype、shape、候选／对照／Golden 数值及计算等级。完整接口见脚本帮助。整数、复数、量化、随机和其他尚未支持的分支保留未完成状态，按相应条款补充适配，不转换为浮点绕过判据。

数值初判由计算器产生，正式验收还需等级用例规模、设备、执行次数、NaN 预填和适用复检证据。报告输入中的明显矛盾（如 L1 MARE 比值 6 却声明数值 PASS）会被拒绝。`render_report.py` 继续负责固定 HTML 和 CSV，不从文字说明推导实测结果。

## 无上下文验证

向新的独立 agent 只提供本 Skill、代码、原始 profile、输出目录及设备／环境约束。任务为生成全量调用清单、按实际 shape/dtype 准备用例、执行可用测试并交付表格与 HTML。不得提供历史结果、预期数量或修复提示。

验收分为三部分：输入清单能回溯原始记录；真实执行能回溯冻结输入、各端调用与数值判定；交付能定位未完成项及失败复现入口。仅有清单和未运行报告不算设备测试通过。独立 agent 的提问、临时写码、执行错误和人工介入次数单独保存，按观察到的缺口修订后重新用新上下文验证。
