// The catalog is the one place a model id is known: a backend a catalog holds under a made-up id is
// reached by that id with no other change, its body posted to its route and its answers in the
// record. A model id matched anywhere else on the way would drift silently past every other pin.

import { expect, test } from "bun:test";
import { answersOf, type Backend } from "../../scripts/classify/backend.ts";
import { classify } from "../../scripts/classify.mts";
import { type Fetch, gatewayClient } from "../../scripts/shared/gateway.ts";
import { TEXT_REQUEST } from "../helpers/classify.ts";
import { GATEWAY_ENV, HOST } from "../helpers/gateway.ts";

/** A model id no catalog names, so only the catalog passed in can reach its backend. */
const MADE_UP = "made-up-decider";

/** The invented route the fake backend posts to. */
const ROUTE = "/v1/made-up";

/** The contract's `backend` literal fixes the names, so this invented route reuses `decisions`. */
const madeUp: Backend = {
  name: "decisions",
  route: ROUTE,
  calibrated: true,
  body: (request, model) => ({ model, asked: request.questions.map((question) => question.name) }),
  answers: (reply, request) => {
    const { yes } = reply as { yes: number };

    return {
      model: `${MADE_UP}-1`,
      answers: answersOf(request, (question) =>
        question.type === "predicate"
          ? { type: "predicate", probability: yes, confidence: null }
          : { type: "refusal" },
      ),
      input_tokens: null,
      output_tokens: null,
    };
  },
};

test("a backend a catalog holds under a made-up id is reached by that id with no other change", async () => {
  const sent: { url: string; body: unknown }[] = [];
  const fetch: Fetch = async (input, init) => {
    sent.push({ url: String(input), body: JSON.parse(String(init?.body)) });
    return Response.json({ yes: 0.5 });
  };
  const client = gatewayClient(GATEWAY_ENV, fetch);
  const names = TEXT_REQUEST.questions.map((question) => question.name);

  const records = await Array.fromAsync(
    classify([TEXT_REQUEST], { model: MADE_UP, client, catalog: new Map([[MADE_UP, madeUp]]) }),
  );

  expect({ sent, records }).toEqual({
    sent: [{ url: `${HOST}${ROUTE}`, body: { model: MADE_UP, asked: names } }],
    records: [
      {
        requested_model: MADE_UP,
        model: `${MADE_UP}-1`,
        backend: "decisions",
        calibrated: true,
        input_tokens: null,
        output_tokens: null,
        attempts: 1,
        failure: null,
        hold: null,
        answers: Object.fromEntries(
          names.map((name) => [
            name,
            name === "kind"
              ? { type: "refusal" }
              : { type: "predicate", probability: 0.5, confidence: null },
          ]),
        ),
      },
    ],
  });
});
