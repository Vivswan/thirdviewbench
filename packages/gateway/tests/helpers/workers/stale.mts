#!/usr/bin/env bun
// A stand-in for a worker whose generated schema is behind its contract: at startup it reads a const
// the schema no longer declares, through the shared read the real workers use, so a test sees the
// one line a stale generated/ gives once the audit's own check is bypassed, before any request is
// read. $STAND_IN_STALE names the module, the schema and the field, three words apart, and when
// unset the line is the sessions worker's: packages/gateway/generated/sessions.schema.ts, turnSchema, reader_rule.

import { type Declared, declaredConst } from "../../../src/shared/cli.mts";

const SESSIONS = "packages/gateway/generated/sessions.schema.ts turnSchema reader_rule";
const BEHIND: Declared = { properties: {} };

const [module = "", name = "", field = ""] = (process.env.STAND_IN_STALE ?? SESSIONS).split(" ");
declaredConst(module, name, BEHIND, field);
