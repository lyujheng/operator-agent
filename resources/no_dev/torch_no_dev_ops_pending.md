# PyTorch 无需开发算子 — 待确认列表

由 LLM 自动判定，待人工审核后合入 `torch_no_dev_ops.md`。

判断原则：不在 device 端启动 compute kernel 的算子无需 FlagGems 开发。

<!-- 运行时自动追加，请勿手动编辑此行以下内容 -->


## memory_management

| # | 算子名 | 判定理由 |
|---|--------|----------|
| 1 | copy_ | copy_ 执行 memcpy（含跨设备/跨 dtype 时的类型转换），属于数据搬移操作。纯同类型同设备场景下不启动 compute kernel；即便涉及类型转换，其语义也归属 memory_management 类中的 _copy_from / copy 范畴，系统提示将 copy 明确列为 no_dev。 |
