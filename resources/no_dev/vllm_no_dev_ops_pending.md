# vLLM 无需开发算子 — 待确认列表

由 LLM 自动判定，待人工审核后合入 `vllm_no_dev_ops.md`。

判断原则：自身不包含可独立开发的计算逻辑的算子无需 FlagGems-vllm 开发。

<!-- 运行时自动追加，请勿手动编辑此行以下内容 -->


## compile_wrapper

| # | 算子名 | 判定理由 |
|---|--------|----------|
| 1 | unified_attention_with_output | 通过 direct_register_custom_op 注册，使用 @eager_break_during_capture，函数体从 forward_context.no_compile_layers 获取 layer 实例后 dispatch 到 layer.forward()，自身不包含任何独立 tensor 计算逻辑。 |
