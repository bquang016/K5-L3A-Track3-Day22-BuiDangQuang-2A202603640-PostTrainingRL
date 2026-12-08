"""Pass-at-k and paired, family-stratified intervals."""

import math
import random
from collections import defaultdict


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k must be ints (not bool)")
    if not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Must satisfy 1 <= k <= n and 0 <= c <= n")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b, and families must be dicts")
    if not _is_int(iters) or iters < 1:
        raise ValueError("iters must be a positive int")
    if not _is_int(seed):
        raise ValueError("seed must be an int")

    keys = set(a.keys())
    if not keys or keys != set(b.keys()) or keys != set(families.keys()):
        raise ValueError("a, b, and families must share the exact same non-empty ID set")

    by_family: dict[str, list[str]] = defaultdict(list)
    for item_id in keys:
        if not isinstance(item_id, str) or not item_id.strip():
            raise ValueError("Each ID must be a non-empty str")
        if not _is_finite_number(a[item_id]) or not _is_finite_number(b[item_id]):
            raise ValueError("Values in a and b must be finite numbers")
        fam = families[item_id]
        if not isinstance(fam, str) or not fam.strip():
            raise ValueError("Each family must be a non-empty str")
        by_family[fam].append(item_id)

    family_deltas: list[list[float]] = []
    all_deltas: list[float] = []
    for fam in sorted(by_family.keys()):
        ids_sorted = sorted(by_family[fam])
        deltas = [float(a[item_id]) - float(b[item_id]) for item_id in ids_sorted]
        family_deltas.append(deltas)
        all_deltas.extend(deltas)

    total_n = len(all_deltas)
    point_est = sum(all_deltas) / total_n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        total = 0.0
        for deltas in family_deltas:
            m = len(deltas)
            for _ in range(m):
                total += deltas[rng.randrange(m)]
        boot_means.append(total / total_n)

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return (float(point_est), float(boot_means[lo_idx]), float(boot_means[hi_idx]))


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if not isinstance(k_list, (list, tuple)):
        raise ValueError("k_list must be a sequence of unique positive ints")
    ks = list(k_list)
    if any(not _is_int(k) or k < 1 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("k_list must contain unique positive ints")

    if not rows:
        return {}

    by_ckpt: dict[str, list[dict]] = defaultdict(list)
    pair_families: dict[tuple[str, str], str] = {}
    pair_sample_indices: dict[tuple[str, str], set[int]] = defaultdict(set)
    pair_counts: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])  # [sampled, greedy]

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        item_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not isinstance(ckpt, str) or not ckpt.strip():
            raise ValueError("Invalid checkpoint")
        if not isinstance(fam, str) or not fam.strip():
            raise ValueError("Invalid family")
        if not isinstance(item_id, str) or not item_id.strip():
            raise ValueError("Invalid id")
        if not _is_int(sample_idx) or sample_idx < 0:
            raise ValueError("Invalid sample_idx")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted, and truncated must be bool")
        if not _is_int(correct) or correct not in (0, 1):
            raise ValueError("correct must be int 0 or 1")
        if not _is_int(length) or length < 0:
            raise ValueError("length must be non-negative int")

        pair = (ckpt, item_id)
        if pair in pair_families and pair_families[pair] != fam:
            raise ValueError(f"Inconsistent family for {pair}")
        pair_families[pair] = fam

        if sample_idx in pair_sample_indices[pair]:
            raise ValueError(f"Duplicate sample_idx {sample_idx} for {pair}")
        pair_sample_indices[pair].add(sample_idx)

        if greedy:
            pair_counts[pair][1] += 1
        else:
            pair_counts[pair][0] += 1

        by_ckpt[ckpt].append(row)

    max_k = max(ks) if ks else 0
    for pair, (n_sampled, n_greedy) in pair_counts.items():
        if n_sampled < 1 or n_greedy != 1:
            raise ValueError(f"Pair {pair} must have >=1 sampled and exactly 1 greedy row")
        if max_k > n_sampled:
            raise ValueError(f"k={max_k} exceeds sampled count {n_sampled} for {pair}")

    def compute_metrics(subset: list[dict]) -> dict:
        by_id_sampled: dict[str, list[int]] = defaultdict(list)
        greedy_corrects: list[int] = []
        formatted_count = 0
        truncated_count = 0
        total_length = 0

        for row in subset:
            if row["greedy"]:
                greedy_corrects.append(row["correct"])
            else:
                by_id_sampled[row["id"]].append(row["correct"])
            if row["formatted"]:
                formatted_count += 1
            if row["truncated"]:
                truncated_count += 1
            total_length += row["length"]

        num_ids = len(by_id_sampled)
        num_rows = len(subset)
        out: dict[str, float] = {}
        for k in ks:
            total_p = sum(pass_at_k(len(cs), sum(cs), k) for cs in by_id_sampled.values())
            out[f"pass_at_{k}"] = float(total_p / num_ids)
        out["greedy_accuracy"] = float(sum(greedy_corrects) / len(greedy_corrects))
        out["format_rate"] = float(formatted_count / num_rows)
        out["truncation_rate"] = float(truncated_count / num_rows)
        out["mean_length"] = float(total_length / num_rows)
        return out

    result: dict[str, dict] = {}
    for ckpt in sorted(by_ckpt.keys()):
        ckpt_rows = by_ckpt[ckpt]
        summary = compute_metrics(ckpt_rows)
        by_fam: dict[str, list[dict]] = defaultdict(list)
        for row in ckpt_rows:
            by_fam[row["family"]].append(row)
        summary["by_family"] = {
            fam: compute_metrics(by_fam[fam]) for fam in sorted(by_fam.keys())
        }
        result[ckpt] = summary

    return result
