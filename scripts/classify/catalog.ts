// Which backend a model id reaches. A decision model is known by its id here and nowhere else; any
// other id is a chat model. A new model on the decisions route is one entry in DECISION_MODELS. A
// new route is one backend file beside this one, its entry here, and its name in the `backend`
// literal of src/thirdviewbench/contracts/classify.py, re-emitted by `bun run bootstrap`.

import type { Backend } from "./backend.ts";
import { chat } from "./chat.ts";
import { decisions } from "./decisions.ts";

/** Which backend each decision model id reaches; an id absent from it is a chat model's. */
export type Catalog = ReadonlyMap<string, Backend>;

/** The decision models by id, each with the backend of its route. */
export const DECISION_MODELS: Catalog = new Map([["gpt-6-luna-decisions", decisions]]);

/** The backend `model` reaches in `catalog`: its decision backend, or chat for any other id. */
export function backendFor(model: string, catalog: Catalog): Backend {
  return catalog.get(model) ?? chat;
}
