import random
import math
import copy
from math import comb
import re
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------- provided: do not edit
ITEMS = ["apple", "pear", "fig", "plum", "kiwi", "lime", "mango", "peach", "grape", "melon",
         "lemon", "cherry", "olive", "date", "guava", "papaya", "quince", "banana", "orange", "apricot"]
# The warehouse the lookup tool reads: item -> units in stock. Every value is different.
STORE = dict(zip(ITEMS, [17, 5, 42, 8, 31, 26, 3, 49, 12, 38, 21, 9, 44, 15, 0, 36, 28, 7, 33, 23]))
# The same warehouse after a delivery: every stock has changed.
RESTOCKED = dict(zip(ITEMS, [30, 11, 2, 47, 19, 6, 40, 13, 35, 1, 27, 45, 16, 4, 22, 10, 48, 25, 14, 39]))

SPECIAL = ["<pad>", "<unk>", "<q>", "</q>", "<call>", "</call>", "<result>", "</result>", "<answer>", "</answer>"]
VOCAB = (SPECIAL + ["what", "is", "stock", "of", "plus", "+", "-", "*", "calc", "lookup", "error"]
         + ITEMS + [str(n) for n in range(100)])
STOI = {token: i for i, token in enumerate(VOCAB)}


def solve(question, store):
    """The correct answer (an int) to a question, computed directly from the store."""
    q = question.split()
    if q[0] == "what":
        a, b = int(q[2]), int(q[4])
        return a + b if q[3] == "+" else a - b
    if len(q) == 7:
        return store[q[2]] + store[q[6]]
    return store[q[2]] + int(q[4])


def random_store(seed):
    """A warehouse with the same items and random stocks (all different, 0 to 49)."""
    values = list(range(50))
    random.Random(seed).shuffle(values)
    return dict(zip(ITEMS, values))


def make_tasks(n, seed):
    """n different tasks, one third of each kind: 'calc', 'add' and 'total'."""
    rng = random.Random(seed)
    tasks, seen = [], set()
    while len(tasks) < n:
        kind = ("calc", "add", "total")[len(tasks) % 3]
        if kind == "calc":
            a, b, op = rng.randrange(50), rng.randrange(50), rng.choice("+-")
            if op == "-" and b > a:
                a, b = b, a
            question = f"what is {a} {op} {b}"
        elif kind == "add":
            question = f"stock of {rng.choice(ITEMS)} plus {rng.randrange(50)}"
        else:
            x = rng.choice(ITEMS)
            y = rng.choice([i for i in ITEMS if i != x])
            question = f"stock of {x} plus stock of {y}"
        if question not in seen:
            seen.add(question)
            tasks.append({"id": f"s{seed}-{len(tasks):03d}", "kind": kind, "question": question})
    return tasks


def teacher_policy(transcript):
    """A scripted expert. Reads the transcript so far and returns the next correct action."""
    toks = transcript.split()
    q = toks[1:toks.index("</q>")]
    results = [toks[i + 1] for i, t in enumerate(toks) if t == "<result>"]
    if q[0] == "what":
        plan = [["calc", q[2], q[3], q[4]]]
    elif len(q) == 7:
        plan = [["lookup", q[2]], ["lookup", q[6]], ["calc", "$0", "+", "$1"]]
    else:
        plan = [["lookup", q[2]], ["calc", "$0", "+", q[4]]]
    if len(results) < len(plan):
        step = [results[int(a[1:])] if a.startswith("$") else a for a in plan[len(results)]]
        return "<call> " + " ".join(step) + " </call>"
    return "<answer> " + results[-1] + " </answer>"


def make_teacher(error_rate, seed):
    """The expert with mistakes: each action is replaced by a wrong one with probability error_rate."""
    rng = random.Random(seed)

    def policy(transcript):
        toks = teacher_policy(transcript).split()
        if rng.random() < error_rate:
            if toks[0] == "<answer>":
                toks[1] = str((int(toks[1]) + 1 + rng.randrange(5)) % 100) if toks[1].isdigit() else "0"
            elif toks[1] == "lookup":
                toks[2] = rng.choice([i for i in ITEMS if i != toks[2]])
            elif rng.random() < 0.5 and toks[2].isdigit():
                toks[2] = str(int(toks[2]) + 1)
            else:
                toks = toks[:-1]
        return " ".join(toks)

    return policy
# ---------------------------------------------------------------- end of provided code


def run_tool(name, args, store):
    """Run the calc or lookup tool; return its output as a string, or 'error'."""
    if name.lower() == "calc":
        if len(args) != 3:
            return "error"

        a, op, b = args
        if not a.isdigit() or not b.isdigit() or op not in ("+", "-", "*"):
            return "error"
        return str(eval(a + op + b))
    elif name.lower() == "lookup":
        if len(args) != 1 or args[0] not in store:
            return "error"
        return store[args[0]]
    else:
        return "error"


def parse_action(text: str) -> dict:
    """Return the first action in text as a dict of type 'call', 'answer', or 'invalid'."""
    s = text.strip()

    call_match = re.match(r"^<call>(.*?)</call>", s, flags=re.DOTALL)
    if call_match:
        tokens = call_match.group(1).strip().split()
        if not tokens or any(tok.startswith("<") for tok in tokens):
            return {"type": "invalid"}
        return {"type": "call", "name": tokens[0], "args": tokens[1:]}

    ans_match = re.match(r"^<answer>(.*?)</answer>", s, flags=re.DOTALL)
    if ans_match:
        tokens = ans_match.group(1).strip().split()
        if len(tokens) != 1 or tokens[0].startswith("<"):
            return {"type": "invalid"}
        return {"type": "answer", "value": tokens[0]}

    return {"type": "invalid"}


def run_episode(policy, task, store, max_calls=4):
    """Run one task: let the policy call tools until it answers, then grade the answer."""
    question = task["question"]
    transcript = "<q> " + question + " </q>"
    status = "budget"
    correct = False
    answer = None
    calls = []

    while len(calls) <= max_calls:
        llm_output = policy(transcript)
        action = parse_action(llm_output)
        if action["type"] != "invalid":
            if action["type"] == "answer":
                status = "answered"
                if action["value"] == str(solve(task["question"], store)):
                    correct = True
                answer = action["value"]
                transcript += f" <answer> {str(answer)} </answer>"
                break

            elif action["type"] == "call":
                if len(calls) == max_calls:
                    break
                name = action["name"]
                args = action["args"]
                result = run_tool(name, args, store)
                calls.append((name, args, str(result)))
                transcript += f" <call> {name} {' '.join(args)} </call> <result> {result} </result>"
        else:
            status = "invalid"
            break

    return {"status": status, "answer": answer, "correct": correct, "transcript": transcript, "calls": calls}


def collect_trajectories(tasks, stores, teacher):
    """Run the teacher on every task in its store; return (kept records, number dropped)."""
    num_dropped = 0
    records = []
    for i in range(len(tasks)):
        record = run_episode(teacher, tasks[i], stores[i])
        if record["correct"]:
            records.append({"id": tasks[i]["id"], "question": tasks[i]["question"], "text": record["transcript"]})
        else:
            num_dropped += 1

    return (records, num_dropped)


def encode_trajectory(text, block_size=40):
    """Token ids and a 0/1 loss mask (1 = written by the model), both padded to block_size."""
    text = text.split(" ")
    if len(text) > block_size:
        raise ValueError
    mask = []
    m = 1
    for i in range(block_size):
        if i >= len(text):
            m = 0
            mask.append(m)
        else:
            if text[i] == "<q>" or text[i] == "<result>":
                m = 0
            mask.append(m)
            if text[i] == "</q>" or text[i] == "</result>":
                m = 1

    for i in range(len(text), block_size):
        text.append("<pad>")

    unk_id = STOI["<unk>"]

    return [STOI.get(token, unk_id) for token in text], mask


class ToolLM(nn.Module):
    """A small causal transformer: token ids (B, T) in, next-token logits (B, T, vocab_size) out."""

    def __init__(self, vocab_size, block_size=40, d_model=48, n_head=4, n_layer=1):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.blocks = nn.ModuleList(
            [nn.TransformerEncoderLayer(d_model, n_head, 4 * d_model, dropout=0.0, batch_first=True, norm_first=True) for i in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, idx):
        T = idx.size(1)
        pos = torch.arange(T, device=idx.device).unsqueeze(0)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        causal = torch.triu(torch.full((T, T), float("-inf"), device=idx.device), diagonal=1)
        for block in self.blocks:
            x = block(x, src_mask=causal)
        x = self.ln_f(x)
        x = self.head(x)
        return x


def sft_loss(logits, ids, mask):
    # logits: (B, T, vocab_size), ids: (B, T), mask: (B, T)
    log_probs = F.log_softmax(logits[:, :-1], dim=-1)                          # (B, T-1, V)
    target_lp = log_probs.gather(2, ids[:, 1:].unsqueeze(-1)).squeeze(-1)      # (B, T-1)
    return -(target_lp * mask[:, 1:]).sum() / mask[:, 1:].sum()


def train_sft(model, ids, mask, steps, batch_size=32, lr=3e-3, generator=None):
    """AdamW on random batches of trajectories; returns each step's loss as a float."""
    N = ids.shape[0]
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    losses = []
    for i in range(steps):
        rows = torch.randint(0, N, (batch_size,), generator=generator)

        loss = sft_loss(model(ids[rows]), ids[rows], mask[rows])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        losses.append(loss.item())
        optimizer.step()

    return losses


def model_policy(model, temperature=1.0, generator=None, max_new_tokens=8):
    """Return policy(transcript) -> the model's next action as text, generated token by token."""
    device = "cpu"

    @torch.no_grad()
    def policy(transcript):
        model.eval()
        tokens = transcript.split(" ")
        unk_id = STOI["<unk>"]
        token_ids = [STOI.get(tok, unk_id) for tok in tokens]

        result = []
        stop_tokens = {"</call>", "</answer>"}

        for _ in range(max_new_tokens):
            context = token_ids[-model.block_size:]
            idx = torch.tensor([context], dtype=torch.long, device=device)

            logits = model(idx)[:, -1, :]
            if temperature == 0:
                new_id = logits.argmax(dim=-1).item()
            else:
                probs = torch.softmax(logits / temperature, dim=-1)
                new_id = torch.multinomial(probs, num_samples=1, generator=generator).item()

            token_str = VOCAB[new_id]
            result.append(token_str)
            token_ids.append(new_id)

            if token_str in stop_tokens:
                break

        return " ".join(result)

    return policy


def run_trials(policy, tasks, store, n_trials, max_calls=4):
    """outcomes[i][j] = 1 if task i was solved in trial j; trials run one after another."""
    outcomes = [[0 for j in range(n_trials)] for i in range(len(tasks))]

    for j in range(n_trials):
        for i in range(len(tasks)):
            d = run_episode(policy, tasks[i], store, max_calls)
            if d["correct"]:
                outcomes[i][j] = 1

    return outcomes


def pass_k(outcomes, k):
    """{'pass_at_k': at least one of k trials succeeds, 'pass_hat_k': all k succeed}, averaged over tasks."""
    if not outcomes:
        raise ValueError
    n = len(outcomes[0])
    for i in outcomes:
        if len(i) != n:
            raise ValueError

    if not outcomes or k > n or k < 1:
        raise ValueError

    pass_at_k = 0
    pass_hat_k = 0

    for i in range(len(outcomes)):
        c = sum(outcomes[i])
        pass_at_k += 1 - comb(n - c, k) / comb(n, k)
        pass_hat_k += comb(c, k) / comb(n, k)

    pass_at_k = pass_at_k / len(outcomes)
    pass_hat_k = pass_hat_k / len(outcomes)

    return {"pass_at_k": round(pass_at_k, 4), "pass_hat_k": round(pass_hat_k, 4)}


def score_with_se(outcomes):
    """{'score', 'se' (across tasks), 'seed_scores' (pass@1 per trial), 'seed_std'} for an outcome matrix."""
    score = 0
    for i in range(len(outcomes)):
        for j in range(len(outcomes[0])):
            score += outcomes[i][j]

    seed_scores = [0 for j in range(len(outcomes[0]))]
    for j in range(len(outcomes[0])):
        for i in range(len(outcomes)):
            seed_scores[j] += outcomes[i][j]
        seed_scores[j] /= len(outcomes)
        seed_scores[j] = round(seed_scores[j], 4)

    if len(seed_scores) > 1:
        mean = sum(seed_scores) / len(seed_scores)
        seed_std = round(math.sqrt(sum([(i - mean) ** 2 for i in seed_scores]) / (len(seed_scores) - 1)), 4)
    else:
        seed_std = None

    if len(outcomes) > 1:
        pi = [sum([j for j in i]) / len(i) for i in outcomes]
        mean_pi = sum(pi) / len(pi)

        s = math.sqrt(sum([(i - mean_pi) ** 2 for i in pi]) / (len(pi) - 1))
        se = round(s / math.sqrt(len(pi)), 4)
    else:
        se = None

    return {"score": round(score / (len(outcomes) * len(outcomes[0])), 4), "se": se, "seed_scores": seed_scores, "seed_std": seed_std}


def compare_checkpoints(old, new):
    """{'gap', 'se_paired', 'se_unpaired', 'verdict'} for two outcome matrices on the same tasks."""
    if len(old) != len(new) or len(old) < 2 or len(new) < 2:
        raise ValueError

    old_mean = [sum(j for j in i) / len(i) for i in old]
    new_mean = [sum(j for j in i) / len(i) for i in new]

    d = [new_mean[i] - old_mean[i] for i in range(len(old_mean))]

    gap = sum(d) / len(d)

    sd = math.sqrt(sum((i - gap) ** 2 for i in d) / (len(d) - 1))

    se_paired = sd / math.sqrt(len(d))

    se_old, se_new = score_with_se(old)["se"], score_with_se(new)["se"]

    se_unpaired = math.sqrt(se_new ** 2 + se_old ** 2)

    if gap > 2 * se_paired:
        verdict = "new is better"
    elif gap < -2 * se_paired:
        verdict = "new is worse"
    else:
        verdict = "cannot tell"

    return {"gap": round(gap, 4), "se_paired": round(se_paired, 4), "se_unpaired": round(se_unpaired, 4), "verdict": verdict}


def contamination_report(tasks, outcomes, train_questions):
    """Score the tasks whose question is in the training data and the held-out tasks separately."""
    seen = []
    held_out = []
    for i in range(len(tasks)):
        if " ".join(tasks[i]["question"].lower().split()) in [" ".join(question.lower().split()) for question in train_questions]:
            seen.append(i)
        else:
            held_out.append(i)

    seen_outcomes = [outcomes[i] for i in seen]
    held_outcomes = [outcomes[i] for i in held_out]

    if not seen_outcomes:
        train_score = None
        train_se = None
    else:
        seen_score_with_se = score_with_se(seen_outcomes)
        train_score, train_se = seen_score_with_se["score"], seen_score_with_se["se"]

    if not held_outcomes:
        held_out_score = None
        held_out_se = None
    else:
        held_out_score_with_se = score_with_se(held_outcomes)
        held_out_score, held_out_se = held_out_score_with_se["score"], held_out_score_with_se["se"]

    if train_score is None or held_out_score is None:
        gap = None
    else:
        gap = round(train_score - held_out_score, 4)

    if train_se is None or held_out_se is None:
        se_gap = None
    else:
        se_gap = round(math.sqrt(train_se ** 2 + held_out_se ** 2), 4)

    return {"seen": {"n": len(seen_outcomes), "score": train_score, "se": train_se}, "held_out": {"n": len(held_outcomes), "score": held_out_score, "se": held_out_se}, "gap": gap, "se_gap": se_gap}


"""Train and evaluate a tool-using agent.

Story: a teacher writes tool trajectories, a checker filters them, and a small transformer is
fine-tuned on what is left with the tool outputs masked out of the loss. The model then runs as the
agent inside your loop, with sampling, and is scored the way an agent benchmark should be scored:
repeated trials, pass@k next to pass^k, a standard error on every number, a paired comparison of
checkpoints, a split by contamination, and a rerun in a changed environment.

Two agents are trained on the same questions. The "memoriser" saw every trajectory in the same
warehouse. The "tool user" saw a different random warehouse for every trajectory.
"""


def pick(pool, per_kind):
    """The first per_kind tasks of each kind."""
    return [t for kind in ("calc", "add", "total") for t in [x for x in pool if x["kind"] == kind][:per_kind]]


def to_tensors(trajectories):
    encoded = [encode_trajectory(t["text"]) for t in trajectories]
    return torch.tensor([e[0] for e in encoded]), torch.tensor([e[1] for e in encoded])


def train_agent(ids, mask, save_at):
    """Supervised fine-tuning from scratch; returns a copy of the model at each step in save_at."""
    torch.manual_seed(0)
    model = ToolLM(len(VOCAB), block_size=40, d_model=48, n_head=4, n_layer=1)
    generator = torch.Generator().manual_seed(0)
    saved, losses, done = {}, [], 0
    for step in save_at:
        losses += train_sft(model, ids, mask, step - done, batch_size=16, lr=3e-3, generator=generator)
        saved[step] = copy.deepcopy(model)
        done = step
    return saved, losses


def evaluate(model, tasks, store, n_trials, max_calls=4):
    """Run the model as the agent at temperature 1.0; one trial is one pass over the benchmark."""
    policy = model_policy(model, temperature=1.0, generator=torch.Generator().manual_seed(1))
    return run_trials(policy, tasks, store, n_trials, max_calls)


def line(name, outcomes):
    s = score_with_se(outcomes)
    return f"{name:<22} score {s['score']:.3f} +- {s['se']:.3f}   one run moves by {s['seed_std']:.3f} between seeds"


def main():
    torch.set_num_threads(1)  # the model is tiny: one thread is faster than many

    # ---- 1. Trajectories from a teacher that is wrong 10% of the time, filtered by the checker ----
    train_tasks = make_tasks(300, seed=0)
    same_store = [STORE] * len(train_tasks)
    random_stores = [random_store(i) for i in range(len(train_tasks))]
    fixed, dropped = collect_trajectories(train_tasks, same_store, make_teacher(0.1, seed=0))
    varied, _ = collect_trajectories(train_tasks, random_stores, make_teacher(0.1, seed=0))
    print(f"teacher trajectories: {len(train_tasks)} tasks, {len(fixed)} kept, {dropped} dropped by the checker")
    print("example:", varied[2]["text"])

    # ---- 2. Supervised fine-tuning with tool outputs masked out of the loss ----
    ids, mask = to_tensors(varied)
    tool_user, losses = train_agent(ids, mask, save_at=(250, 600, 700))
    memoriser, _ = train_agent(*to_tensors(fixed), save_at=(700,))
    result_mask = torch.zeros_like(mask)
    result_mask[:, 1:] = (ids[:, :-1] == STOI["<result>"]).long()
    with torch.no_grad():
        logits = tool_user[700](ids)
        own, tool = sft_loss(logits, ids, mask).item(), sft_loss(logits, ids, result_mask).item()
    print(f"\nloss on the model's own tokens: {sum(losses[:20]) / 20:.2f} at the start, {own:.3f} after 700 steps")
    print(f"loss on tool outputs, which were never a training target: {tool:.2f}")

    # ---- 3. A benchmark: 30 tasks that are also in the training data, 30 that are not ----
    train_questions = [t["question"] for t in varied]
    kept_tasks = [t for t in train_tasks if t["question"] in set(train_questions)]
    fresh = [t for t in make_tasks(400, seed=1) if t["question"] not in set(train_questions)]
    bench = pick(kept_tasks, 10) + pick(fresh, 10)
    runs = {step: evaluate(model, bench, STORE, n_trials=8) for step, model in tool_user.items()}
    final = runs[700]
    print(f"\nbenchmark: {len(bench)} tasks, 8 trials each, temperature 1.0")
    print("tool user, pass@1 of each trial:", score_with_se(final)["seed_scores"])
    for step in runs:
        print(line(f"tool user, step {step}", runs[step]))

    # ---- 4. pass@k (at least one of k trials) against pass^k (all k trials) ----
    for name, outcomes in (("step 250", runs[250]), ("step 700", final)):
        print(f"\n{name}:  k   pass@k   pass^k")
        for k in (1, 2, 4, 8):
            m = pass_k(outcomes, k)
            print(f"           {k}   {m['pass_at_k']:.3f}    {m['pass_hat_k']:.3f}")

    # ---- 5. Is a gap between two checkpoints real? ----
    print()
    for old, new in ((250, 700), (600, 700)):
        c = compare_checkpoints(runs[old], runs[new])
        print(f"step {old} -> {new}: gap {c['gap']:+.3f}, paired SE {c['se_paired']:.3f} "
              f"(unpaired {c['se_unpaired']:.3f}): {c['verdict']}")

    # ---- 6. Contamination: tasks seen in training against held-out tasks ----
    memo_run = evaluate(memoriser[700], bench, STORE, n_trials=8)
    print()
    for name, outcomes in (("tool user", final), ("memoriser", memo_run)):
        r = contamination_report(bench, outcomes, train_questions)
        print(f"{name}: seen {r['seen']['score']:.3f} (n={r['seen']['n']}), held out {r['held_out']['score']:.3f} "
              f"(n={r['held_out']['n']}), gap {r['gap']:+.3f} +- {r['se_gap']:.3f}")

    # ---- 7. A perturbed benchmark: same questions, the warehouse after a delivery ----
    print()
    for name, model, before in (("tool user", tool_user[700], final), ("memoriser", memoriser[700], memo_run)):
        after = evaluate(model, bench, RESTOCKED, n_trials=4)
        print(f"{name}: {score_with_se(before)['score']:.3f} in the training warehouse, "
              f"{score_with_se(after)['score']:.3f} after the stocks change")

    # ---- 8. The harness is part of the score ----
    tight = evaluate(tool_user[700], bench, STORE, n_trials=4, max_calls=2)
    print(f"\ntool user with a budget of 2 tool calls instead of 4: {score_with_se(tight)['score']:.3f}")

    episode = run_episode(model_policy(tool_user[700], 1.0, torch.Generator().manual_seed(5)), bench[-1], STORE)
    print("\none episode:", episode["transcript"])
    print("status:", episode["status"], "| correct:", episode["correct"])


if __name__ == "__main__":
    main()