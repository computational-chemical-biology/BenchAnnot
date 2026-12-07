"""Module containing Biopython GBK parsing and UniProt REST API mapping logic."""

import hashlib
import io
import json
from pathlib import Path
import time
import requests
from requests.adapters import HTTPAdapter
import pandas as pd
import numpy as np
from Bio import SeqIO
from typing import Dict, List, Optional, Union

from benchannot.io.gff import parse_gff3
from benchannot.paths import ANALYSIS_ROOT


def clean_id(val: str) -> str:
    """Strip generic prefixes from IDs to ensure clean API mapping."""
    return str(val).replace("cds-", "").strip() if pd.notna(val) else np.nan


def get_best_mapping(candidates, mapping_dict):
    """Return the first mapped value from a list of candidates, or NaN."""
    if not isinstance(candidates, list):
        return np.nan
    for cand in candidates:
        if cand in mapping_dict:
            return mapping_dict[cand]
    return np.nan


def parse_eggnog_candidates(eggnog_gff_path: str) -> Dict[str, List[str]]:
    """Parse eggNOG GFF and return {orf_id: [candidate_ids]} mapping."""
    eggnog_df = parse_gff3(eggnog_gff_path, parse_attributes=True)
    eggnog_df["orf_id"] = eggnog_df.apply(
        lambda row: f"{row['Start']}_{row['End']}_{row['Strand']}", axis=1
    )

    eggnog_ids_dict = {}
    for _, row in eggnog_df.iterrows():
        target = row.get("em_target", np.nan)
        pref = row.get("em_Preferred_name", np.nan)
        eggnog_ids_dict[row["orf_id"]] = [
            x for x in [target, pref] if pd.notna(x) and str(x).strip() != ""
        ]

    return eggnog_ids_dict


def parse_gbk_identifiers(filepath: str, tool: str) -> pd.DataFrame:
    """Extract ORF IDs and tool-specific database cross-references from GenBank files."""
    extracted_ids = []
    for record in SeqIO.parse(filepath, "genbank"):
        for feature in record.features:
            if feature.type == "CDS":
                start = int(feature.location.start) + 1
                end = int(feature.location.end)
                strand = "+" if feature.location.strand == 1 else "-"
                orf_id = f"{start}_{end}_{strand}"
                extracted_val = None

                if tool == "Reference":
                    for xref in feature.qualifiers.get("db_xref", []):
                        if xref.startswith("UniProt"):
                            extracted_val = xref.split(":")[1]
                elif tool == "Prokka":
                    inferences = feature.qualifiers.get("inference", [None])
                    if inferences[0]:
                        for inf in inferences:
                            if "UniProtKB" in inf:
                                extracted_val = inf.split(":")[2]
                elif tool == "Bakta":
                    for note in feature.qualifiers.get("note", []):
                        if "UniRef:UniRef" in note:
                            extracted_val = note.rsplit("_", 1)[-1]
                elif tool == "PGAP":
                    for inf in feature.qualifiers.get("inference", []):
                        if "RefSeq" in inf:
                            extracted_val = inf.split(":")[3]

                extracted_ids.append({"orf_id": orf_id, f"{tool}_ID": extracted_val})
    return pd.DataFrame(extracted_ids)


def _build_uniprot_session() -> requests.Session:
    """Create a keep-alive HTTP session so polls reuse TLS connections."""
    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=4, pool_maxsize=4)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "BenchAnnot/1.0"})
    return session


DEFAULT_UNIPROT_CACHE_DIR = ANALYSIS_ROOT / "assets" / "uniprot_cache" / "prokaryotic"


def _mapping_cache_path(
    cache_dir: Path,
    real_from: str,
    real_to: str,
    tax_arg: Optional[str],
    clean_ids: List[str],
) -> tuple[Path, str]:
    canonical_ids = "\n".join(sorted(clean_ids))
    key_material = f"{real_from}\t{real_to}\t{tax_arg or ''}\n{canonical_ids}"
    digest = hashlib.sha256(key_material.encode("utf-8")).hexdigest()
    tax_tag = f"__tax_{tax_arg}" if tax_arg else ""
    filename = f"{real_from}__to__{real_to}{tax_tag}__{digest[:16]}.json"
    return Path(cache_dir) / filename, digest


def _try_load_cached_mapping(
    candidate_path: Path, expected_digest: str
) -> Optional[pd.DataFrame]:
    if not candidate_path.exists():
        return None
    try:
        payload = json.loads(candidate_path.read_text(encoding="utf-8"))
        meta = payload.get("metadata", {})
        tsv_text = payload.get("tsv", "")
        if meta.get("query_sha256") != expected_digest:
            return None
        cached_df = (
            pd.read_csv(io.StringIO(tsv_text), sep="\t", dtype=str)
            if tsv_text.strip()
            else pd.DataFrame(columns=["From", "To"])
        )
        if len(cached_df) == meta.get("row_count", -1):
            return cached_df
    except Exception as exc:
        print(f"    [!] Ignoring unreadable cache {candidate_path.name}: {exc}")
    return None


def safe_uniprot_mapping(
    id_list: List[str],
    from_db: str,
    to_db: str = "UniProtKB",
    tax_id: str = None,
    *,
    chunk_size: int = 5000,
    cache_dir: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """Map identifiers via verified local cache first, falling back to UniProt REST API.

    Checks ``cache_dir`` (if provided) and the repository's committed
    ``DEFAULT_UNIPROT_CACHE_DIR`` for a SHA-256-verified snapshot matching the
    exact query set. On a cache miss, queries ``rest.uniprot.org`` over a pooled
    keep-alive ``requests.Session`` and writes a new cache file when complete.
    """
    api_map = {
        "GI number": "GI_number",
        "EMBL/GenBank/DDBJ": "EMBL-GenBank-DDBJ",
        "Gene Name": "Gene_Name",
        "STRING": "STRING",
        "UniProtKB_AC-ID": "UniProtKB_AC-ID",
        "RefSeq_Protein": "RefSeq_Protein",
    }
    real_from = api_map.get(from_db, from_db)
    real_to = api_map.get(to_db, to_db)

    clean_ids = list(
        dict.fromkeys(
            str(i).strip() for i in id_list if pd.notna(i) and str(i).strip() != ""
        )
    )
    if not clean_ids:
        return pd.DataFrame(columns=["From", "To"])

    effective_tax = (
        str(tax_id)
        if tax_id is not None and real_from in ["Gene_Name", "EMBL-GenBank-DDBJ"]
        else None
    )

    write_cache_dir = Path(cache_dir) if cache_dir is not None else DEFAULT_UNIPROT_CACHE_DIR
    cache_path, query_digest = _mapping_cache_path(
        write_cache_dir, real_from, real_to, effective_tax, clean_ids
    )

    search_dirs: List[Path] = []
    if cache_dir is not None:
        search_dirs.append(Path(cache_dir))
    if DEFAULT_UNIPROT_CACHE_DIR not in search_dirs:
        search_dirs.append(DEFAULT_UNIPROT_CACHE_DIR)

    for candidate_dir in search_dirs:
        candidate_path, _ = _mapping_cache_path(
            candidate_dir, real_from, real_to, effective_tax, clean_ids
        )
        cached_df = _try_load_cached_mapping(candidate_path, query_digest)
        if cached_df is not None:
            print(
                f"  > Mapping: {from_db} -> {to_db} ({len(clean_ids)} IDs) "
                f"[cached: {len(cached_df)} rows]."
            )
            return cached_df

    print(f"  > Mapping: {from_db} -> {to_db} ({len(clean_ids)} IDs)...")
    submit_url = "https://rest.uniprot.org/idmapping/run"
    session = _build_uniprot_session()
    host_unreachable = False

    def map_chunk(chunk_ids: List[str]) -> Optional[pd.DataFrame]:
        nonlocal host_unreachable
        payload = {"from": real_from, "to": real_to, "ids": ",".join(chunk_ids)}
        if effective_tax is not None:
            payload["taxId"] = effective_tax

        job_id = None
        connect_failures = 0
        for attempt in range(5):
            try:
                response = session.post(submit_url, data=payload, timeout=(10, 60))
                if response.status_code in (400, 413):
                    print(
                        f"    [-] API rejected chunk ({real_from}, {len(chunk_ids)} IDs, "
                        f"HTTP {response.status_code}): {response.text[:200]}"
                    )
                    return None
                response.raise_for_status()
                job_id = response.json().get("jobId")
                if job_id:
                    break
            except requests.exceptions.ConnectionError as e:
                connect_failures += 1
                print(
                    f"    [-] Submit retry {attempt + 1}/5 ({real_from}, "
                    f"{len(chunk_ids)} IDs): {e}"
                )
            except Exception as e:
                print(
                    f"    [-] Submit retry {attempt + 1}/5 ({real_from}, "
                    f"{len(chunk_ids)} IDs): {e}"
                )
            time.sleep(min(2 * (attempt + 1), 8))
        if not job_id:
            if connect_failures == 5:
                host_unreachable = True
            return None

        status_url = f"https://rest.uniprot.org/idmapping/status/{job_id}"
        job_ready = False
        consecutive_errors = 0
        for poll_idx in range(90):
            try:
                status_res = session.get(
                    status_url, allow_redirects=False, timeout=(8, 30)
                )
            except Exception as e:
                consecutive_errors += 1
                if consecutive_errors >= 8:
                    print(
                        f"    [-] Aborting status poll for {job_id} after "
                        f"{consecutive_errors} consecutive network errors: {e}"
                    )
                    return None
                time.sleep(2)
                continue

            consecutive_errors = 0
            if status_res.status_code in (302, 303):
                job_ready = True
                break
            if status_res.status_code in (429, 500, 502, 503, 504):
                time.sleep(3)
                continue
            if status_res.status_code >= 400:
                print(
                    f"    [-] Status HTTP {status_res.status_code} for {job_id}: "
                    f"{status_res.text[:200]}"
                )
                return None

            try:
                status_data = status_res.json()
            except Exception:
                time.sleep(2)
                continue

            final_status = status_data.get("jobStatus")
            if final_status in ("RUNNING", "NEW", "QUEUED"):
                time.sleep(2)
                continue
            if final_status == "FINISHED" or (
                final_status is None
                and ("results" in status_data or "failedIds" in status_data)
            ):
                job_ready = True
                break
            if final_status in ("ERROR", "FAILED", "SERVER_ERROR"):
                errors = status_data.get("errors", "")
                print(f"    [-] UniProt job {job_id} failed ({final_status}): {errors}")
                return None
            time.sleep(2)

        if not job_ready:
            print(f"    [-] UniProt job {job_id} timed out waiting for completion.")
            return None

        result_url = f"https://rest.uniprot.org/idmapping/stream/{job_id}?format=tsv"
        for attempt in range(5):
            try:
                result_res = session.get(result_url, timeout=(10, 90))
                result_res.raise_for_status()
                if result_res.text.strip():
                    df_res = pd.read_csv(
                        io.StringIO(result_res.text), sep="\t", dtype=str
                    )
                    if {"From", "To"}.issubset(df_res.columns):
                        return df_res
                return pd.DataFrame(columns=["From", "To"])
            except Exception as e:
                print(
                    f"    [-] Stream retry {attempt + 1}/5 ({real_from}, {job_id}): {e}"
                )
                time.sleep(min(2 * (attempt + 1), 8))
        return None

    all_mapped = []
    pending = []
    try:
        for i in range(0, len(clean_ids), chunk_size):
            chunk = clean_ids[i : i + chunk_size]
            if host_unreachable:
                pending.append(chunk)
                continue
            mapped = map_chunk(chunk)
            if mapped is None:
                pending.append(chunk)
            else:
                all_mapped.append(mapped)
            if i + chunk_size < len(clean_ids):
                time.sleep(0.5)

        if host_unreachable:
            print(
                "    [!!] rest.uniprot.org is unreachable; "
                "skipping sub-chunk rescue passes."
            )

        for round_no in range(3):
            if not pending or host_unreachable:
                break
            split_pending: List[List[str]] = []
            for chunk in pending:
                if len(chunk) > 200:
                    mid = len(chunk) // 2
                    split_pending.append(chunk[:mid])
                    split_pending.append(chunk[mid:])
                else:
                    split_pending.append(chunk)
            pending = split_pending
            print(
                f"    [!] Retrying {len(pending)} sub-chunk(s), "
                f"rescue pass {round_no + 1}/3..."
            )
            remaining = []
            for chunk in pending:
                if host_unreachable:
                    remaining.append(chunk)
                    continue
                mapped = map_chunk(chunk)
                if mapped is None:
                    remaining.append(chunk)
                else:
                    all_mapped.append(mapped)
                time.sleep(1)
            pending = remaining
    finally:
        session.close()

    if pending:
        lost = sum(len(c) for c in pending)
        sample = ", ".join(pending[0][:5])
        print(f"    [!!] Gave up on {len(pending)} chunk(s) ({lost} IDs): {sample} ...")

    if all_mapped:
        final_df = pd.concat(all_mapped, ignore_index=True)
        final_df["From"] = final_df["From"].astype(str)
        final_df["To"] = final_df["To"].astype(str)
        final_df = (
            final_df.drop_duplicates(subset=["From", "To"])
            .sort_values(["From", "To"])
            .reset_index(drop=True)
        )
        print(f"    -> Success: Mapped {len(final_df)} IDs via {from_db}.")
    else:
        print(f"    -> Success: 0 IDs mapped via {from_db}.")
        final_df = pd.DataFrame(columns=["From", "To"])

    if cache_path is not None and not pending:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_payload = {
            "metadata": {
                "from_db": real_from,
                "to_db": real_to,
                "tax_id": effective_tax,
                "query_count": len(clean_ids),
                "query_sha256": query_digest,
                "row_count": len(final_df),
            },
            "tsv": final_df.to_csv(sep="\t", index=False) if not final_df.empty else "",
        }
        tmp_path = cache_path.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps(cache_payload, ensure_ascii=True, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        tmp_path.replace(cache_path)

    return final_df


def build_candidate_map(mapping_df: pd.DataFrame) -> Dict[str, List[str]]:
    """Group a (From, To) mapping table into {source_id: [target_ids...]}.

    UniProt idmapping may return several target accessions for one source ID
    (e.g. strain-level RefSeq entries). Retaining them all avoids an arbitrary
    single-accession pick and makes downstream matching deterministic.
    """
    if mapping_df is None or mapping_df.empty or not {"From", "To"}.issubset(
        mapping_df.columns
    ):
        return {}
    valid = mapping_df[["From", "To"]].dropna()
    candidates = {}
    for source, group in valid.groupby("From", sort=False):
        targets = sorted({str(v).strip() for v in group["To"] if str(v).strip() != ""})
        if targets:
            candidates[str(source)] = targets
    return candidates


def smart_eggnog_mapping(
    id_list: List[str],
    tax_id: str = None,
    *,
    cache_dir: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """2-Tier Cascade Strategy for eggNOG output (STRING -> GI number).

    eggNOG em_target identifiers are locus tags (e.g. 224308.BSU00010), not
    EMBL/GenBank/DDBJ accessions. Gene Name mapping is excluded because it
    returns ambiguous cross-species hits. UniRef100 clustering downstream
    resolves strain-level differences.
    """
    mapped_df = pd.DataFrame()
    unmapped_ids = id_list.copy()

    string_df = safe_uniprot_mapping(
        unmapped_ids,
        from_db="STRING",
        to_db="UniProtKB",
        tax_id=tax_id,
        cache_dir=cache_dir,
    )
    if not string_df.empty and "From" in string_df.columns:
        mapped_df = pd.concat([mapped_df, string_df], ignore_index=True)
        mapped_from = set(string_df["From"].astype(str))
        unmapped_ids = [i for i in unmapped_ids if str(i) not in mapped_from]

    if not unmapped_ids:
        return mapped_df.reset_index(drop=True)

    numeric_ids, orig_to_clean = [], {}

    for full_id in unmapped_ids:
        clean_val = full_id.split(".", 1)[1] if "." in str(full_id) else full_id
        orig_to_clean[str(clean_val)] = full_id
        if str(clean_val).isdigit():
            numeric_ids.append(str(clean_val))

    if numeric_ids:
        gi_df = safe_uniprot_mapping(
            numeric_ids,
            from_db="GI number",
            to_db="UniProtKB",
            tax_id=tax_id,
            cache_dir=cache_dir,
        )
        if not gi_df.empty and "From" in gi_df.columns:
            gi_df = gi_df.copy()
            gi_df["From"] = gi_df["From"].astype(str).map(orig_to_clean)
            gi_df = gi_df.dropna(subset=["From"])
            mapped_df = pd.concat([mapped_df, gi_df], ignore_index=True)

    return mapped_df.reset_index(drop=True)


def _series_match(tool_vals: pd.Series, ref_vals: pd.Series) -> pd.Series:
    """Element-wise match: True where the reference value is in the tool's candidates.

    Supports both scalar tool columns (backward compatible) and list-valued
    candidate columns produced by build_candidate_map.
    """
    hits = []
    for t, r in zip(tool_vals, ref_vals):
        if pd.isna(r):
            hits.append(False)
        elif isinstance(t, list):
            hits.append(r in t)
        else:
            hits.append(False if pd.isna(t) else t == r)
    return pd.Series(hits, index=tool_vals.index)


def calculate_id_metrics(
    df_func: pd.DataFrame, tools: List[str], ref_source: str = "Reference"
) -> pd.DataFrame:
    """Calculate the Exact Match and Cluster Match rates against the reference.

    Tool UniProt/UniRef columns may hold a single accession or a list of
    candidate accessions; a gene matches when the reference value is among them.
    """
    results = []
    total_uniprot_ref = df_func[f"UniProt_{ref_source}"].notna().sum()
    total_cluster_ref = df_func[f"Cluster_{ref_source}"].notna().sum()

    for tool in tools:
        uniprot_matches = _series_match(
            df_func[f"UniProt_{tool}"], df_func[f"UniProt_{ref_source}"]
        ).sum()
        uniprot_rate = (
            (uniprot_matches / total_uniprot_ref) * 100 if total_uniprot_ref > 0 else 0
        )

        cluster_matches = _series_match(
            df_func[f"Cluster_{tool}"], df_func[f"Cluster_{ref_source}"]
        ).sum()
        cluster_rate = (
            (cluster_matches / total_cluster_ref) * 100 if total_cluster_ref > 0 else 0
        )

        results.append(
            {
                "Annotation Tool": tool,
                "Exact UniProt Rate (%)": round(uniprot_rate, 2),
                "UniRef100 Cluster Rate (%)": round(cluster_rate, 2),
                "Ref. IDs Available (100%)": total_uniprot_ref,
                "UniProt Matches (n)": uniprot_matches,
                "Cluster Matches (n)": cluster_matches,
            }
        )
    return pd.DataFrame(results)