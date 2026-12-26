# Changelog

## 0.1.0 (2026-12-26)


### Features

* audit command over the session logs ([913432d](https://github.com/Vivswan/thirdviewbench/commit/913432dad2e9f3fb279c22b2c1d3bc4487b498a0))
* audit several sessions at once, with the route's retries and a lost turn listed for the rerun ([4a59fee](https://github.com/Vivswan/thirdviewbench/commit/4a59feea8a7ae7b4be64a24cf84ee346200e6dc3))
* carry every assistant text since the previous turn in the Turn record ([29c79b3](https://github.com/Vivswan/thirdviewbench/commit/29c79b317bb10266daed5d299ee5a774443f77e0))
* classify script ([d01ad6f](https://github.com/Vivswan/thirdviewbench/commit/d01ad6f7fd42e71aad2271c5cfc5173ca91d9716))
* content-named sessions and trajectory pointers in a source ([221af16](https://github.com/Vivswan/thirdviewbench/commit/221af167829510937f533650f727e8c3af43ca43))
* contracts module and the sessions script ([f89344b](https://github.com/Vivswan/thirdviewbench/commit/f89344b7a60fca18f9d02cfa65e7f99b9b20b623))
* default-deny data tiers with a hook, CI check and layout test ([fea8652](https://github.com/Vivswan/thirdviewbench/commit/fea86525f64981e462f0a05a1d02dff8be0f8d97))
* draft worker for model-written queries and checklists ([85733ab](https://github.com/Vivswan/thirdviewbench/commit/85733ab82f950330a67aef8c4a3fecc1a85003a3))
* embed worker for session vectors ([522de31](https://github.com/Vivswan/thirdviewbench/commit/522de31c88c944badb4830d83b99e0f3760b991e))
* go past a log the sessions worker refuses and list it for the rerun ([346ea4c](https://github.com/Vivswan/thirdviewbench/commit/346ea4c90623881ca1a78b76c42caafbcdb5d7c5))
* hold the audit to a units file and report the classifier against its labels ([1c7613c](https://github.com/Vivswan/thirdviewbench/commit/1c7613cccb99abc1728ab7b5af9d710a61576094))
* parse the scripts' command lines with commander ([85ca9e2](https://github.com/Vivswan/thirdviewbench/commit/85ca9e208014e5acd7849905c8672e76b0a618b8))
* pause the audit once on a budget hold and ask the held call again ([0cfcdf4](https://github.com/Vivswan/thirdviewbench/commit/0cfcdf49605a8e32b53b6b09d97487178ed8d2c5))
* read the sessions worker's logs from a requests file ([3c13c8c](https://github.com/Vivswan/thirdviewbench/commit/3c13c8c6c78c686b9701192475c3a6b1d00d750a))
* relays and notices are no reader turn, and the reader rule carries a version ([b48e4d9](https://github.com/Vivswan/thirdviewbench/commit/b48e4d92576542f0f51ecf58196c0293230ead54))
* render script ([550cace](https://github.com/Vivswan/thirdviewbench/commit/550cace2c2869f674927aa51c0ff90c0a69eef8a))
* retry a render timeout like a worker death, with the failure line's kind ([1b2e8e7](https://github.com/Vivswan/thirdviewbench/commit/1b2e8e7c5b0e95a201dfa45eb784c363f375577e))
* retry gateway failures in classify and record an exhausted call ([a0237ab](https://github.com/Vivswan/thirdviewbench/commit/a0237ab18cd017bac06a8d2038f63d0d2d9a845b))
* root check over a data tier ([e93d098](https://github.com/Vivswan/thirdviewbench/commit/e93d09829aaccb5f1feaf573ca185dc1f184e1d8))
* run a window of requests at once within each session's workers ([98591b3](https://github.com/Vivswan/thirdviewbench/commit/98591b3b4d2fd7862a3279bcfd8c26ab6f79a3da))
* skip the subagent logs when the audit walks a folder ([29c8b51](https://github.com/Vivswan/thirdviewbench/commit/29c8b5144901eb9778e5b90bca14f6f2a90f0cd4))


### Bug Fixes

* keep a test line under the fleet's line cap ([f1b75df](https://github.com/Vivswan/thirdviewbench/commit/f1b75dfbc5c9e3b6e23402e9224b45b9e8ff3297))
* keep two test lines under the fleet's line cap ([8c0c60b](https://github.com/Vivswan/thirdviewbench/commit/8c0c60b6c945c0b1a78de5e3041264160ea8e78a))
* mark the Popen encoding argument for the fleet's semgrep gate ([9276a93](https://github.com/Vivswan/thirdviewbench/commit/9276a93de2035789ac42e5964d9521ec6fab5d23))
* no worker writes a record carrying a lone surrogate ([6366ae4](https://github.com/Vivswan/thirdviewbench/commit/6366ae4eba5e163e3a2fdddd228decccaea523b0))
* run the data tier hook through bun and trust the CI workspace ([d4c5efd](https://github.com/Vivswan/thirdviewbench/commit/d4c5efd0943ef83667fe571a3f0d169cb997963a))
* spell out PNG files and pin the closed details reply by its blue balance ([ff59f79](https://github.com/Vivswan/thirdviewbench/commit/ff59f7961ba45f0d251bde4c77792b664f890c4f))
* test scratch folders under one root per run, gone with the run ([b65185c](https://github.com/Vivswan/thirdviewbench/commit/b65185ceb3e16abe1f30f71503ea7d5baefccbd0))
