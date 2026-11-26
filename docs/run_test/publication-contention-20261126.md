# 飞书发布去重与锁忙延后

已发布且与当前测试证据指纹一致的报告，直接返回原发布回执，不获取渲染锁或发布锁，不调用飞书 API。判断读取当前测试证据，不能仅相信可能滞后的 `current.json`。获得发布锁后再次检查，避免两个发布者先后重复发布。

`publish-lock.db` 的锁忙返回 `status=deferred`、`reason=publication_lock_busy`、`retry=next_scan`。批量扫描单独输出 `deferred` 和 `deferred_results`；不计入发布失败、成功或未变化。后续轮次仍扫描原 PR，释放锁后继续原发布流程。CLI 单次发布也输出延后状态并正常退出。

只将专用发布锁的 SQLite BUSY/LOCKED 识别为延后。真实结果数据库异常、磁盘故障、飞书拒绝和远端写入结果不确定仍保留原错误及断点保护。暂存报告没有完成回执，不能当作已发布跳过。测试及基线数据不变。

回归覆盖真实 SQLite 写锁争用、锁释放后的自动重试、已发布跳过、结果更新但渲染指针滞后、并发完成后的二次检查、暂存续传、损坏回执和 Python 3.10 错误识别。

Assisted-by: OpenAI Codex
