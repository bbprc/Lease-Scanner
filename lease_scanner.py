import os, json, re, argparse, time, hashlib
from typing import List, Dict, Any, Optional
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError, APIStatusError

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from bs4 import BeautifulSoup
import pandas as pd
import tiktoken

from tenacity import (
    retry, stop_after_attempt, wait_exponential_jitter,
    retry_if_exception_type
)
load_dotenv()

SCAN_MODEL        = os.getenv("LEASE_SCAN_MODEL", "gpt-4.1-mini")
VERIFY_MODEL      = os.getenv("LEASE_VERIFY_MODEL", "gpt-4.1")

MAX_INPUT_TOKENS  = int(os.getenv("LEASE_SCAN_MAX_INPUT_TOKENS", "120000"))
CHUNK_TOKENS      = int(os.getenv("LEASE_SCAN_CHUNK_TOKENS", "7000"))
TEMPERATURE       = float(os.getenv("LEASE_SCAN_TEMPERATURE", "0"))
TIMEOUT           = int(os.getenv("LEASE_SCAN_TIMEOUT", "120"))
HEAD_TIMEOUT      = int(os.getenv("LEASE_SCAN_HEAD_TIMEOUT", "20"))

TPM_BUDGET        = int(os.getenv("LEASE_SCAN_TPM_BUDGET", "180000"))

CONTEXT_BUDGET    = int(os.getenv("LEASE_SCAN_CONTEXT_BUDGET", "110000"))

OPENAI_REQUEST_SLEEP = float(os.getenv("OPENAI_REQUEST_SLEEP", "1.5"))

SEC_USER_AGENT    = os.getenv("SEC_USER_AGENT", "Robert Choi (bobchoi@ucdavis.edu) - research script")
SEC_REFERER       = "https://www.sec.gov/"
POLITENESS_SLEEP  = float(os.getenv("SEC_POLITENESS_SLEEP", "0.8"))

CACHE_DIR = Path(os.getenv("LEASE_SCAN_CACHE_DIR", ".lease_cache"))
CACHE_DIR.mkdir(parents=True, exist_ok=True)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("Missing OPENAI_API_KEY. Put it in backend/.env or the environment.")
client = OpenAI(api_key=OPENAI_API_KEY)

SYSTEM_PROMPT = (
    "You are a careful contract analyst. "
    "Return ONE valid JSON object that follows the schema requested by the user instructions. "
    "Use short, exact quotes for evidence."
)

TASK_PROMPT_HEADER = r"""
You are given one or more text CHUNKS from the same contract. Output ONE JSON object
with these fields (strings unless noted):

- is_debt_contract: "Y"/"N"
- has_indebtedness_covenant: "Y"/"N"
- has_max_leverage_covenant: "Y"/"N"
- has_max_lease_covenant: "Y"/"N"

Lease tests (6) as "1"/"0"/"NA":
  op_lease_in_indebt, op_lease_in_leverage, op_lease_standalone,
  syn_lease_in_indebt, syn_lease_in_leverage, syn_lease_standalone

- DV: "1" if any of the 6 tests is 1 else "0"
- gaap_clause_type: "Frozen" | "Floating" | "Mixed"
- gaap_negotiation: "Y"/"N"
- asc842_adopted: "Y" | "N" | "Unknown"
- evidence: short quotes + section cites (join with " | ")

Rules:
- Work only from the provided CHUNKS. Do not assume content outside them.
- If not supported by the CHUNKS, use "N"/"0"/"NA" as appropriate.
- Indebtedness: negative covenant limiting additional debt (with baskets).
- Max leverage ratio: covenant limiting leverage (Consolidated/Total/Funded).
- Max lease covenant: explicit cap/basket specifically on lease obligations.

Lease tests:
  1) Operating leases counted in Indebtedness/Attributable Indebtedness → 1 else 0/NA.
  2) Operating leases included in leverage ratio numerator (via Funded Indebtedness, etc.) → 1 else 0/NA.
  3) Standalone operating lease cap/basket → 1 else 0/NA.
  4) Synthetic leases in Indebtedness/Attributable Indebtedness → 1 else 0/NA.
  5) Synthetic leases included in leverage ratio numerator → 1 else 0/NA.
  6) Standalone cap/basket including synthetic/capitalized/purchase-money → 1 else 0/NA.

GAAP:
- Frozen = ratios fixed to GAAP as of a date (or pre-change until amendment).
- Floating = GAAP “as in effect from time to time”.
- Mixed = floating reference plus freeze or “amend to preserve intent”.

gaap_negotiation: "Y" if language says amend/negotiate to preserve intent.

asc842_adopted:
- "Y" if ASC 842 named or finance-lease mapping stated;
- "N" if pre-842 frozen/excluded;
- "Unknown" otherwise.
"""

TASK_PROMPT_RULES = r"""
FINAL MERGE instructions:
You will receive a JSON array of partial outputs (from batches of chunks). Merge them into ONE final JSON object:

- is_debt_contract: "Y" if any partial says "Y", else "N".
- For each covenant flag: "Y" if any partial says "Y", else "N".
- Lease tests (6): "1" if any partial is "1"; "0" if all partials are "0"; "NA" only if the relevant covenant does not exist anywhere.
- DV: "1" if any of the 6 tests is "1" else "0".
- gaap_clause_type: choose best-supported; use "Mixed" only if both floating and freeze/amend appear.
- gaap_negotiation: "Y" if any partial is "Y" else "N".
- asc842_adopted: "Y" if any partial says "Y"; "N" if some partial clearly freezes pre-842/excludes; otherwise "Unknown".
- evidence: concatenate the strongest short quotes + cites with " | ".
"""

def _browser_headers():
    return {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36; " + SEC_USER_AGENT
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": SEC_REFERER,
        "Connection": "keep-alive",
    }

def _make_session() -> requests.Session:
    s = requests.Session()
    retry = Retry(
        total=6, connect=3, read=3,
        backoff_factor=1.2,
        status_forcelist=[403, 429, 500, 502, 503, 504],
        allowed_methods=["GET", "HEAD"],
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    s.mount("https://", adapter)
    s.mount("http://", adapter)
    return s

SESSION = _make_session()

def _cache_path(url: str) -> Path:
    h = hashlib.sha256(url.encode("utf-8")).hexdigest()[:40]
    return CACHE_DIR / f"{h}.html"

def _swap_host(url: str) -> Optional[str]:
    if "://www.sec.gov" in url:
        return url.replace("://www.sec.gov", "://sec.gov")
    if "://sec.gov" in url:
        return url.replace("://sec.gov", "://www.sec.gov")
    return None

def head_ok(url: str) -> bool:
    try:
        time.sleep(POLITENESS_SLEEP)
        r = SESSION.get(
            url, timeout=HEAD_TIMEOUT,
            headers={**_browser_headers(), "Range": "bytes=0-2047"},
            allow_redirects=True
        )
        if 200 <= r.status_code < 400:
            return True
        alt = _swap_host(url)
        if alt:
            time.sleep(POLITENESS_SLEEP)
            r2 = SESSION.get(
                alt, timeout=HEAD_TIMEOUT,
                headers={**_browser_headers(), "Range": "bytes=0-2047"},
                allow_redirects=True
            )
            return 200 <= r2.status_code < 400
        return False
    except Exception:
        return False

def fetch_text(url: str, refresh_cache: bool=False) -> str:
    cp = _cache_path(url)
    if cp.exists() and not refresh_cache:
        return cp.read_text(encoding="utf-8", errors="ignore")

    time.sleep(POLITENESS_SLEEP)
    r = SESSION.get(url, timeout=TIMEOUT, headers=_browser_headers(), allow_redirects=True)
    if not (200 <= r.status_code < 400):
        alt = _swap_host(url)
        if alt:
            time.sleep(POLITENESS_SLEEP)
            r = SESSION.get(alt, timeout=TIMEOUT, headers=_browser_headers(), allow_redirects=True)
    r.raise_for_status()

    html = r.text
    cp.write_text(html, encoding="utf-8")
    soup = BeautifulSoup(html, "lxml")
    for t in soup(["script", "style"]):
        t.extract()
    text = soup.get_text("\n", strip=True)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text

ENC = tiktoken.get_encoding("cl100k_base")

def token_count(s: str) -> int:
    return len(ENC.encode(s))

def chunk_text(s: str, max_tokens: int) -> List[str]:
    toks = ENC.encode(s)
    return [ENC.decode(toks[i:i+max_tokens]) for i in range(0, len(toks), max_tokens)]

def estimate_request_tokens(user_header: str, chunks: List[str]) -> int:
    overhead = token_count(user_header) + 30
    payload = sum(token_count(f"[CHUNK {i}]\n{ch}") + 8 for i, ch in enumerate(chunks, 1))
    return overhead + payload + 100

def pack_batches(link: str, chunks: List[str], tpm_budget: int, ctx_budget: int) -> List[List[str]]:
    user_header = (
        TASK_PROMPT_HEADER + "\n" +
        f"Document link: {link}\n" +
        "You are analyzing ONLY the following CHUNKS. "
        "Return one JSON object based solely on these CHUNKS.\n"
    )
    batches, cur = [], []
    for ch in chunks:
        trial = cur + [ch]
        est = estimate_request_tokens(user_header, trial)
        if cur and (est > (tpm_budget - 2000) or est > (ctx_budget - 2000)):
            batches.append(cur)
            cur = [ch]
        else:
            cur = trial
    if cur:
        batches.append(cur)
    return batches

def lower_budget_from_error(tpm_budget: int, err: Exception) -> int:
    msg = str(err)
    m = re.search(r"Limit\s+(\d+).*Requested\s+(\d+)", msg)
    if not m:
        return max(50000, int(tpm_budget * 0.7))
    limit = int(m.group(1))
    return max(50000, int(limit * 0.8))

@retry(
    reraise=True,
    stop=stop_after_attempt(8),
    wait=wait_exponential_jitter(initial=1, max=40),
    retry=(retry_if_exception_type(RateLimitError) | retry_if_exception_type(APIStatusError)),
)
def call_model_batch(link: str, batch_chunks: List[str], model: str, hints: Optional[Dict[str, bool]] = None) -> Dict[str, Any]:
    time.sleep(OPENAI_REQUEST_SLEEP)

    hints_line = ""
    if hints is not None:
        hints_line = (
            f"HINTS (not definitive): any_operating_and_indebt={bool(hints.get('any_operating_and_indebt'))}, "
            f"any_synthetic={bool(hints.get('any_synthetic'))}. If a hint is True, double-check before answering 0/NA.\n"
        )

    user_header = (
        TASK_PROMPT_HEADER +
        f"\nDocument link: {link}\n" +
        hints_line +
        "You are analyzing ONLY the following CHUNKS:\n"
    )

    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_header}]
    for i, ch in enumerate(batch_chunks, 1):
        messages.append({"role": "user", "content": f"[CHUNK {i}]\n{ch}"})

    resp = client.chat.completions.create(
        model=model,
        temperature=TEMPERATURE,
        response_format={"type": "json_object"},
        messages=messages, # type: ignore
    )
    return json.loads(resp.choices[0].message.content) # type: ignore

@retry(
    reraise=True,
    stop=stop_after_attempt(6),
    wait=wait_exponential_jitter(initial=1, max=20),
    retry=(retry_if_exception_type(RateLimitError) | retry_if_exception_type(APIStatusError)),
)
def call_model_reduce(link: str, partial_rows: List[Dict[str, Any]], model: str) -> Dict[str, Any]:
    time.sleep(OPENAI_REQUEST_SLEEP)

    user_header = (
        TASK_PROMPT_HEADER + "\n" + TASK_PROMPT_RULES +
        f"\nDocument link: {link}\n"
        "Partial rows (JSON array) follow; produce ONE final merged JSON object for the entire document."
    )
    partial_json = json.dumps(partial_rows, ensure_ascii=False)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_header},
        {"role": "user", "content": partial_json}
    ]

    resp = client.chat.completions.create(
        model=model,
        temperature=TEMPERATURE,
        response_format={"type": "json_object"},
        messages=messages, # type: ignore
    )
    return json.loads(resp.choices[0].message.content) # type: ignore

# =========================
# Row helpers
# =========================
def is_iffy(row: Dict[str, Any]) -> bool:
    if row.get("status") != "ok":
        return False
    ev = (row.get("evidence") or "").strip()
    gaap = (row.get("gaap_clause_type") or "").strip()
    asc = (row.get("asc842_adopted") or "").strip()
    debt = row.get("is_debt_contract") == "Y"
    has_ind = row.get("has_indebtedness_covenant") == "Y"
    has_lev = row.get("has_max_leverage_covenant") == "Y"
    if len(ev) < 80: return True
    if gaap == "Mixed": return True
    if asc == "Unknown": return True
    if debt and (not has_ind and not has_lev): return True
    return False

def prefer_verified(scan_row: Dict[str, Any], verify_row: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(scan_row)
    changed = []
    keys_to_compare = [
        "is_debt_contract","has_indebtedness_covenant","has_max_leverage_covenant",
        "has_max_lease_covenant","op_lease_in_indebt","op_lease_in_leverage",
        "op_lease_standalone","syn_lease_in_indebt","syn_lease_in_leverage",
        "syn_lease_standalone","DV","gaap_clause_type","gaap_negotiation","asc842_adopted"
    ]
    for k in keys_to_compare:
        if verify_row.get(k) and verify_row[k] != scan_row.get(k):
            merged[k] = verify_row[k]
            changed.append(k)
    ev_scan = (scan_row.get("evidence") or "")
    ev_ver  = (verify_row.get("evidence") or "")
    merged["evidence"] = ev_ver if len(ev_ver) > len(ev_scan) else ev_scan
    merged["verified_with_gpt41"] = "Y"
    merged["verify_note"] = "changed: " + ", ".join(changed) if changed else "no changes"
    return merged

def make_doc_hints(doc_text: str) -> Dict[str, bool]:
    s = doc_text.lower()
    any_oper = bool(re.search(r"\boperating lease", s))
    any_indebt = bool(re.search(r"\bindebtedness\b|\battributable indebtedness\b", s))
    any_syn = bool(re.search(r"\bsynthetic lease\b|\bsilo\b|sale[- ]?leaseback.*financ", s))
    return {
        "any_operating_and_indebt": any_oper and any_indebt,
        "any_synthetic": any_syn,
    }

def empty_row_with_error(link: str, error_message: str) -> Dict[str, Any]:
    return {
        "link": link,
        "is_debt_contract": "N",
        "has_indebtedness_covenant": "N",
        "has_max_leverage_covenant": "N",
        "has_max_lease_covenant": "N",
        "op_lease_in_indebt": "NA",
        "op_lease_in_leverage": "NA",
        "op_lease_standalone": "NA",
        "syn_lease_in_indebt": "NA",
        "syn_lease_in_leverage": "NA",
        "syn_lease_standalone": "NA",
        "DV": "0",
        "gaap_clause_type": "Frozen",
        "gaap_negotiation": "N",
        "asc842_adopted": "Unknown",
        "evidence": "",
        "status": "error",
        "error_message": (error_message or "")[:500],
        "verified_with_gpt41": "N",
        "verify_note": "",
    }

def process_single_link(url: str, skip_precheck: bool=False, refresh_cache: bool=False, verify_iffy: bool=False):
    """Process one URL and return a final JSON row (dict)."""
    if not skip_precheck and not head_ok(url):
        return empty_row_with_error(url, "Precheck failed or URL not reachable.")

    try:
        doc = fetch_text(url, refresh_cache=refresh_cache)
        raw_chunks = chunk_text(doc, CHUNK_TOKENS)
        doc_hints = make_doc_hints(doc)

        tpm_budget = TPM_BUDGET
        ctx_budget = CONTEXT_BUDGET

        batches = pack_batches(url, raw_chunks, tpm_budget, ctx_budget)
        partial_rows = []
        for b in batches:
            time.sleep(OPENAI_REQUEST_SLEEP)
            prow = call_model_batch(url, b, model=SCAN_MODEL, hints=doc_hints)
            prow["link"] = url
            prow["status"] = "ok"
            prow["error_message"] = ""
            partial_rows.append(prow)

        final_row = call_model_reduce(url, partial_rows, model=VERIFY_MODEL)
        final_row["status"] = "ok"
        final_row["error_message"] = ""
        final_row["verified_with_gpt41"] = "N"
        final_row["verify_note"] = ""
        final_row["link"] = url

        if verify_iffy and is_iffy(final_row):
            try:
                time.sleep(OPENAI_REQUEST_SLEEP)
                vrow = call_model_reduce(url, partial_rows, model=VERIFY_MODEL)
                vrow["status"] = "ok"
                vrow["error_message"] = ""
                final_row = prefer_verified(final_row, vrow)
            except Exception as ve:
                final_row["verified_with_gpt41"] = "Y"
                final_row["verify_note"] = f"verify failed: {ve.__class__.__name__}"

        return final_row
    except Exception as e:
        return empty_row_with_error(url, f"Processing error: {e.__class__.__name__}: {e}")

def process_csv(input_csv: str, output_csv: str, test_only: bool=False,
                skip_precheck: bool=False, refresh_cache: bool=False,
                verify_iffy: bool=False):
    """Batch driver: read links from CSV, write results to CSV (append-as-you-go)."""
    df_in = pd.read_csv(input_csv)
    if "link" not in df_in.columns:
        raise ValueError("Input CSV must have a 'link' column.")

    rows_out: List[Dict[str, Any]] = []
    total = len(df_in)

    for idx, url in enumerate(df_in["link"].dropna().astype(str), start=1):
        print(f"[{idx}/{total}] Checking: {url}")
        if not skip_precheck:
            if not head_ok(url):
                msg = "Precheck failed or URL not reachable (even with small GET/headers/host-fallback)"
                print(f"  !! {msg}")
                rows_out.append(empty_row_with_error(url, msg))
                pd.DataFrame(rows_out).to_csv(output_csv, index=False)
                continue
        else:
            print("  (skip-precheck enabled)")

        if test_only:
            ok_row = empty_row_with_error(url, "")
            ok_row["status"] = "ok"
            ok_row["error_message"] = ""
            rows_out.append(ok_row)
            pd.DataFrame(rows_out).to_csv(output_csv, index=False)
            continue

        print(f"[{idx}/{total}] Processing: {url}")
        try:
            doc = fetch_text(url, refresh_cache=refresh_cache)
            raw_chunks = chunk_text(doc, CHUNK_TOKENS)
            doc_hints = make_doc_hints(doc)

            tpm_budget = TPM_BUDGET
            ctx_budget = CONTEXT_BUDGET

            while True:
                batches = pack_batches(url, raw_chunks, tpm_budget, ctx_budget)
                try:
                    partial_rows = []
                    for b_i, b in enumerate(batches, 1):
                        print(f"   - Scan batch {b_i}/{len(batches)} (<= TPM {tpm_budget}, CTX {ctx_budget})")
                        time.sleep(OPENAI_REQUEST_SLEEP)
                        prow = call_model_batch(url, b, model=SCAN_MODEL, hints=doc_hints)
                        prow["link"] = url
                        prow["status"] = "ok"
                        prow["error_message"] = ""
                        partial_rows.append(prow)
                    break
                except RateLimitError as rl:
                    new_budget = lower_budget_from_error(tpm_budget, rl)
                    print(f"   !! RateLimitError. Reducing TPM {tpm_budget} -> {new_budget} and retrying…")
                    tpm_budget = new_budget
                    continue
                except APIStatusError as api_err:
                    msg = str(api_err)
                    if ("maximum context length" in msg or
                        "context length" in msg or
                        "context_length_exceeded" in msg):
                        new_ctx = max(60000, int(ctx_budget * 0.9))
                        print(f"   !! Context too large. Reducing CONTEXT_BUDGET {ctx_budget} -> {new_ctx} and retrying…")
                        ctx_budget = new_ctx
                        continue
                    raise

            print("   - Merging partial results…")
            final_row = call_model_reduce(url, partial_rows, model=VERIFY_MODEL)
            final_row["status"] = "ok"
            final_row["error_message"] = ""
            final_row["verified_with_gpt41"] = "N"
            final_row["verify_note"] = ""
            final_row["link"] = url

            if verify_iffy and is_iffy(final_row):
                try:
                    time.sleep(OPENAI_REQUEST_SLEEP)
                    vrow = call_model_reduce(url, partial_rows, model=VERIFY_MODEL)
                    vrow["status"] = "ok"
                    vrow["error_message"] = ""
                    final_row = prefer_verified(final_row, vrow)
                except Exception as ve:
                    final_row["verified_with_gpt41"] = "Y"
                    final_row["verify_note"] = f"verify failed: {ve.__class__.__name__}"

            rows_out.append(final_row)
            pd.DataFrame(rows_out).to_csv(output_csv, index=False)

        except Exception as e:
            msg = f"Processing error: {e.__class__.__name__}: {e}"
            print(f"  !! {msg}")
            rows_out.append(empty_row_with_error(url, msg))
            pd.DataFrame(rows_out).to_csv(output_csv, index=False)

    print(f"Done. Wrote {output_csv}")

def main():
    ap = argparse.ArgumentParser(
        description="Lease covenant scan with SEC-friendly headers, retries, host fallback, cache, and auto-batching."
    )
    ap.add_argument("--input", required=True, help="Path to CSV with a 'link' column.")
    ap.add_argument("--output", required=True, help="Path to output CSV.")
    ap.add_argument("--test-only", action="store_true", help="Only test link reachability; do not call the model.")
    ap.add_argument("--skip-precheck", action="store_true", help="Skip URL precheck.")
    ap.add_argument("--refresh-cache", action="store_true", help="Ignore cache and refetch HTML.")
    ap.add_argument("--verify-iffy", action="store_true", help="Re-check iffy rows with the verify model and prefer it.")
    args = ap.parse_args()

    process_csv(
        args.input, args.output,
        test_only=args.test_only,
        skip_precheck=args.skip_precheck,
        refresh_cache=args.refresh_cache,
        verify_iffy=args.verify_iffy
    )

if __name__ == "__main__":
    main()