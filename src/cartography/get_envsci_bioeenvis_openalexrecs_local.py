from lit_utility_functions import *
from set_up import *

import duckdb
import Levenshtein
import polars as pl
import polars_distance
from rapidfuzz import process, fuzz

import scipy
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm
import unicodedata

# Setup DuckDB ---
con = duckdb.connect()
con.execute("""
    SET s3_endpoint='biosphere-s3.france-bioinformatique.fr';
    SET s3_url_style='path';
    SET s3_use_ssl=true;
    SET http_timeout = 500
""")

# Load HAL Data ---
authors_hal_pl = pl.read_csv(Path(rootdir, "data", "author_bioeenvis_meta_df.csv")) #Authors having published as affiliated with an FR institution
pubs_hal_pl = (
    pl.read_csv(Path(rootdir, "data", "publications_bioeenvis_meta_df.csv"))
    .filter(pl.col("producedDateY_i") >= 2005)
    .with_columns(pl.col("doiId_s").str.to_lowercase())
)
all_struct_ids_pl = pl.read_csv(Path(rootdir, "data", "all_bioeenvis_struct_ids_series.csv"))

#Retrieve works recorded in HAL from OpenAlex ——————────────────────────────────────────────────────────────────────────
# Split by DOI ---
pubs_with_doi = pubs_hal_pl.filter(
    (pl.col("doiId_s").is_not_null()) & (pl.col("doiId_s") != "")
)
pubs_without_doi = pubs_hal_pl.filter(
    (pl.col("doiId_s").is_null()) | (pl.col("doiId_s") == "")
)

#Check columns in works table
works_schema = con.execute("""
    SELECT * FROM read_parquet('s3://openalex/works.parquet')
    LIMIT 0
""").description
works_columns = [col[0] for col in works_schema]

#Load basic info for all works
works_pl = con.execute("""
    SELECT
        id, doi, display_name, publication_year
    FROM read_parquet('s3://openalex/works.parquet')
    WHERE publication_year >= 2005
""").pl()

#Match by DOI
pubs_hal_pl_matched = pubs_hal_pl.join(
    works_pl,
    on="doiId_s",
    how="left"
)

#Subset remaining works to be matched
unmatched_pl = pl.concat([
    pubs_hal_pl_matched.filter(pl.col("openalex_id").is_null()),
    pubs_without_doi],
    how='vertical'
)

#Retrieve with fuzzy matching  ——————───────────────────────────────────────────────────────────────────────────────────
# ── Constants ─────────────────────────────────────────────────────────────────
YEAR_WINDOW     = 1        # compare HAL year Y against works from Y-1 to Y+1
TFIDF_THRESHOLD = 0.5      # min cosine similarity to pass a work to the fuzz stage
FUZZ_THRESHOLD  = 85       # min token_set_ratio to accept a confirmed match
TOP_K           = 10       # number of TF-IDF candidates to rerank per HAL title
HAL_BATCH       = 500      # number of HAL titles to densify at once (memory control)

title_matches = []

# ── Collect the unique years present in the unmatched HAL set ─────────────────
# We iterate by HAL year, not works year, since HAL titles drive the queries.
hal_years = sorted(
    unmatched_pl["producedDateY_i"].drop_nulls().unique().to_list()
)

for year in tqdm(hal_years, desc="Year"):

    # ── 1. Pull works for the year window directly from DuckDB ────────────────
    # Predicate pushdown on the parquet file means DuckDB only reads the
    # row-groups whose min/max statistics overlap the year range —
    # far faster and cheaper than loading all 300M works into Python.
    works_year_pl = con.execute("""
        SELECT
            id,
            display_name,
            primary_location.source.display_name AS journal_oa
        FROM read_parquet('s3://openalex/works.parquet')
        WHERE publication_year BETWEEN ? AND ?
    """, [year - YEAR_WINDOW, year + YEAR_WINDOW]).pl()

    if len(works_year_pl) == 0:
        continue

    # ── 2. Normalise works titles once (before fitting the vectorizer) ─────────
    # Lowercase + strip here rather than inside the vectorizer so we keep one
    # clean copy of the original-case titles for rapidfuzz (which lowercases
    # internally — no need to pre-process for it).
    works_titles_orig = works_year_pl["display_name"].to_list()
    works_titles_norm = [(t or "").lower().strip() for t in works_titles_orig]
    works_ids         = works_year_pl["id"].to_list()
    works_journals    = works_year_pl["journal_oa"].to_list()

    # ── 3. Fit a fresh TF-IDF vectorizer on this year's works ─────────────────
    # We re-fit per year rather than globally because:
    #   a) we can't hold 300M works in memory to fit globally
    #   b) IDF values are still meaningful within a year window —
    #      n-grams that are rare in 2012's literature are penalised correctly
    # max_features caps vocabulary size, keeping the sparse matrix bounded.
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",     # character n-grams bounded by word edges
        ngram_range=(3, 4),     # trigrams + 4-grams: tolerant of typos/hyphens
        min_df=2,               # drop n-grams seen in only one title (noise)
        sublinear_tf=True,      # replace raw count with 1+log(count)
        dtype=np.float32,       # half the memory of float64
        max_features=300_000,   # hard cap on vocabulary: limits matrix width
    )
    # fit_transform learns vocabulary + IDF from works, then encodes them.
    # Shape: (n_works_in_window, vocab_size) — sparse CSR
    works_matrix = vectorizer.fit_transform(works_titles_norm)

    # ── 4. Get the HAL titles for this exact year ──────────────────────────────
    hal_group = unmatched_pl.filter(pl.col("producedDateY_i") == year)
    hal_titles_orig = hal_group["title_s"].to_list()
    hal_titles_norm = [(t or "").lower().strip() for t in hal_titles_orig]
    hal_docids      = hal_group["docid"].to_list()

    # .transform reuses the vocabulary + IDF learned from works above.
    # Any HAL n-gram absent from that vocabulary is silently zeroed out —
    # this is fine; it just means rare HAL-specific terms are unrepresented.
    # Shape: (n_hal_in_year, vocab_size) — sparse CSR
    hal_matrix = vectorizer.transform(hal_titles_norm)

    # ── 5. Compute cosine similarity in HAL-side batches ──────────────────────
    # We never materialise the full (n_hal × n_works) matrix.
    # Instead we densify HAL_BATCH rows at a time:
    #   HAL_BATCH=500, n_works=15M → each slice is 500 × 15M × 4 bytes ≈ 30 GB
    # That's still large; reduce HAL_BATCH further if memory is tight.
    # The works_matrix stays sparse throughout — never densified.
    for start in range(0, len(hal_titles_norm), HAL_BATCH):
        end       = min(start + HAL_BATCH, len(hal_titles_norm))
        hal_batch = hal_matrix[start:end]   # (batch, vocab) sparse

        # Sparse × sparse.T → dense (batch, n_works).
        # sklearn L2-normalises both matrices at fit/transform time,
        # so this dot product directly equals cosine similarity.
        sims = (hal_batch @ works_matrix.T).toarray()

        for local_i in range(sims.shape[0]):
            global_hal_i = start + local_i
            row = sims[local_i]   # 1-D array of cosine scores, length = n_works

            # ── 6. Top-k retrieval ─────────────────────────────────────────────
            # argpartition is O(n) — rearranges the array so the TOP_K highest
            # values land at the end, without fully sorting the whole array.
            # We then sort only those TOP_K positions: O(TOP_K log TOP_K) ≈ O(1).
            # Full argsort on 15M values would be O(n log n) — 100× slower.
            if len(row) <= TOP_K:
                topk = np.argsort(row)[::-1]
            else:
                part = np.argpartition(row, -TOP_K)[-TOP_K:]
                topk = part[np.argsort(row[part])[::-1]]

            # Drop candidates that didn't clear the cosine threshold.
            # This avoids paying rapidfuzz costs on implausible matches.
            topk = topk[row[topk] >= TFIDF_THRESHOLD]
            if len(topk) == 0:
                continue

            # ── 7. Rapidfuzz reranking ─────────────────────────────────────────
            # We call token_set_ratio on at most TOP_K pairs — never on all works.
            # token_set_ratio: tokenises both strings, scores the sorted
            # intersection + remainders. Handles word reordering and subtitles.
            hal_orig   = hal_titles_orig[global_hal_i]
            best_score = -1
            best_idx   = None
            best_tfidf = 0.0

            for j, w_idx in enumerate(topk):
                score = fuzz.token_set_ratio(hal_orig, works_titles_orig[w_idx])
                if score > best_score:
                    best_score = score
                    best_idx   = w_idx
                    best_tfidf = float(row[w_idx])

            if best_score >= FUZZ_THRESHOLD:
                title_matches.append({
                    "docid":           hal_docids[global_hal_i],
                    "openalex_id":     works_ids[best_idx],
                    "matched_title":   works_titles_orig[best_idx],
                    "matched_journal": works_journals[best_idx],
                    "fuzz_score":      best_score,
                    "tfidf_score":     best_tfidf,
                })

    # ── 8. Explicitly free the large objects before the next year ─────────────
    # Python's garbage collector will eventually reclaim these, but with objects
    # this large it's safer to be explicit — avoids two year-slices coexisting.
    del works_matrix, hal_matrix, works_year_pl, sims

# ── Collect ───────────────────────────────────────────────────────────────────
matches_pl = pl.DataFrame(title_matches) if title_matches else pl.DataFrame()

#———————————————————————————————————————————————————————————————————————————————————————————————————————————————————————
#Extract FR authors from HAL ———————————————————————————————————————————————————————————————————————————————————————————
#———————————————————————————————————————————————————————————————————————————————————————————————————————————————————————
def normalize_author_name(full_name: str) -> str:
    """
    Normalize a full name by:
    1. Removing leading/trailing special characters (except hyphens, apostrophes, and spaces).
    2. Removing any non-name special characters in the middle (except hyphens, apostrophes, and spaces).
    3. Converting to lowercase.
    """
    if not isinstance(full_name, str):
        return ""

    # Step 1: Remove leading/trailing special characters (except hyphens, apostrophes, and spaces)
    normalized = re.sub(r'^[^\w]+|[^\w]+$', '', full_name, flags=re.UNICODE)

    # Step 2: Remove any remaining non-name special characters in the middle (except hyphens, apostrophes, and spaces)
    normalized = re.sub(r'[^\w\-\'\s]', '', normalized, flags=re.UNICODE)
    normalized = re.sub(r'[-]', ' ', normalized, flags=re.UNICODE)

    #  Step 3/ Normalized unicode and remove diacritics
    normalized = unicodedata.normalize('NFKD', normalized)  # Normalize Unicode (NFKD decomposes characters, e.g., 'é' -> 'e' + '´')
    normalized = ''.join([c for c in normalized if not unicodedata.combining(c)])  # Remove diacritics
    normalized = re.sub(r'\s+', ' ', normalized).strip()  # Remove extra whitespace

    # Step 3: Convert to lowercase and strip any remaining whitespace
    return normalized.strip().lower()

#Format author names ———————————————————————————————————————————————————————————————————————————————————————————————————
authors_hal_pl = authors_hal_pl.with_columns(
    pl.col("full_name").map_elements(normalize_author_name).alias("full_name_normalized"),
    pl.col("first_name").map_elements(normalize_author_name).alias("first_name_normalized"),
    pl.col("last_name").map_elements(normalize_author_name).alias("last_name_normalized")
).with_columns(
    pl.col('full_name_normalized').str.len_chars().alias("full_name_nchars")
)

#Extract the range of publication years with the FR for each author (removing 5-year gaps)——————————————————————————————
pubs_hal_df = pd.read_csv(Path(rootdir, "data", "publications_bioeenvis_meta_df.csv"), encoding='utf-8')
pubs_hal_df["structHasAuthId_fs"] = pubs_hal_df["structHasAuthId_fs"].apply(parse_col)
pubs_author_affil = extract_hal_author_affiliation(df=pubs_hal_df, drop_duplicate_pairs=False)
pubs_author_affil_pl = pl.from_pandas(pubs_author_affil).\
    filter(pl.col("struct_id").is_in(all_struct_ids_pl['struct_id'].cast(pl.String).to_list())) #Subset struc_id to keep only those in the FR
pubs_author_affil_yrs_pl = (
    pubs_author_affil_pl
    .join(pubs_hal_pl[['docid', 'producedDateY_i']], on='docid', how='left')
    .unique(subset=['docid', 'author_docid', 'producedDateY_i'])
    .filter(pl.col('producedDateY_i').is_not_null())
    .join(authors_hal_pl, on='author_docid', how='left')
    .sort(by=['orcid', 'author_docid', 'producedDateY_i'])
)

#Get those with an ORCID and de-duplicate them by ORCID ——————————————————————————————
authors_hal_worcid_deduped = (
    authors_hal_pl
    .filter(pl.col("orcid").is_not_null() & (pl.col("orcid") != ""))
    .sort(by='valid', descending=True)
    .unique(subset=['orcid'], keep='first', maintain_order=True)
)
check_duped = authors_hal_worcid_deduped.filter(pl.col('full_name_normalized').is_duplicated())

#Deduplicate the others that don't have an ORCID ———–———————————————————————————————————
#Only keep authors without orcid
authors_hal_norcid = (
    authors_hal_pl
    .filter(pl.col("orcid").is_null() | (pl.col("orcid") == ""))
    .filter(~(pl.col("first_name_normalized").is_null() | (pl.col("first_name_normalized") == "") |
              pl.col("last_name_normalized").is_null() | (pl.col("last_name_normalized") == "")))
)

#Remove those with a full_name or person_id in the df with orcid
authors_hal_norcid_sub = (
    authors_hal_norcid
    .join(authors_hal_worcid_deduped, on=['first_name_normalized', 'last_name_normalized'], how="anti")
    .join(authors_hal_worcid_deduped, on="person_i", how="anti")
)

#Assign priority for by validity
authors_hal_norcid_sorted = authors_hal_norcid_sub.sort(
    by=["first_name_normalized", "last_name_normalized", "valid", "full_name_nchars"],
    descending=[False, False, True, True]
)

#Remove rows without person_i when at least one instance of the first and last name have an associated person_i
authors_hal_norcid_deduped = (
    authors_hal_norcid_sorted
    .group_by("first_name_normalized", "last_name_normalized")
    .map_groups(
        lambda group: (
            group.filter(pl.col("person_i").is_not_null())  # Keep only non-null person_i rows
            if group["person_i"].is_not_null().any()  # If any non-null person_i exists in the group
            else group  # Otherwise, keep all rows
        )
    )
)

#When there is at least one record with a person_i and a preferred status, remove the others
authors_hal_norcid_deduped = (
    authors_hal_norcid_deduped
    .group_by(["person_i"])
    .map_groups(
        lambda group: (
            group.filter(pl.col("valid") == "PREFERRED")  # Keep only PREFERRED records
            if group["valid"].eq("PREFERRED").any() and group["person_i"].is_not_null().any()  # If any PREFERRED exists in the group
            else group  # Otherwise, keep all rows
        )
    )
)

#Remove other duplicates based on first and last name normalized
authors_hal_norcid_deduped = (authors_hal_norcid_deduped
                              .unique(subset='full_name_normalized', keep='first') #Sometimes the first and last names are mixed up
                              .unique(subset=['first_name_normalized', 'last_name_normalized'], keep='first'))


#Concatenate authors with and without orcid ———–————————————————————————————————–——————————————————————————————————————
authors_hal_deduped = pl.concat([authors_hal_worcid_deduped, authors_hal_norcid_deduped], how='vertical')

#Fuzzy match author full-names with up to two character replacements ———–—————————————————————————————————————————–—————
#Anne Honegger and Anne Honneger
authors_hal_deduped_wfirstname = authors_hal_deduped.filter(pl.col('first_name_normalized').str.len_chars() > 2)

full_names_list = authors_hal_deduped_wfirstname["full_name_normalized"].to_list()
# Compute the distance matrix in one go
distance_matrix = process.cdist(
    full_names_list,
    full_names_list,
    scorer=Levenshtein.distance,
    score_cutoff=None,  # No cutoff, compute all distances
    dtype=np.int64
)

# Convert to Polars DataFrame
distmat_ar = pl.DataFrame(
    distance_matrix,
    schema=[f"name_{i}" for i in range(len(full_names_list))],
).to_numpy()

# --- Cluster ---
condensed_distmat = distmat_ar[np.triu_indices(distmat_ar.shape[0], k=1)]
Z = scipy.cluster.hierarchy.linkage(condensed_distmat, method="complete")
cluster_labels = scipy.cluster.hierarchy.fcluster(Z, t=2, criterion='distance')

# Use candidate_ids instead of distmat.index — now always aligned with distmat_ar
cluster_pl = pl.DataFrame({"full_name_normalized": full_names_list, "name_cluster": cluster_labels})

#Merge back with full df and fill in cluster ID
authors_hal_deduped_clust = (authors_hal_deduped
                             .join(cluster_pl, on="full_name_normalized", how="left")
                             .sort(by='name_cluster', descending=False)
                             )
authors_hal_deduped_clust = (
    authors_hal_deduped_clust.with_columns(
        pl.when(pl.col('name_cluster').is_null())
        .then(pl.row_index() + 1 + pl.col("name_cluster").max())
        .otherwise(pl.col('name_cluster')).alias('author_deduped_id')
    )
    .sort(by='author_deduped_id', descending=False)
    .with_row_index()
)

#Could run a by-token match with statistics like in HydroNYMS, but

#Join back to author-years ———–——————————————————————————————————————
cols_to_keep = ['author_docid', 'producedDateY_i']
#Join on ORCID as highest priority
group_cols = ['orcid']
authors_with_docids_and_years = (
    authors_hal_deduped_clust.drop('author_docid')
    .join(
        pubs_author_affil_yrs_pl.select(cols_to_keep+group_cols),
        on=group_cols,
        how="left"
    )
)

# For unmatched rows, join on person_i
unmatched_after_orcid = (authors_with_docids_and_years.filter(pl.col("orcid").is_null())
                         .select(authors_hal_deduped_clust.columns))
group_cols = ["person_i"]
matched_on_person_i = (
    unmatched_after_orcid.drop('author_docid')
    .join(
        pubs_author_affil_yrs_pl.select(cols_to_keep+group_cols),
        on=group_cols,
        how="left"
    )
)

# For still unmatched rows, join on first_name_normalized + last_name_normalized
unmatched_after_person_i = (matched_on_person_i.filter(pl.col("person_i").is_null())
                            .select(authors_hal_deduped_clust.columns))
group_cols = ["first_name_normalized", "last_name_normalized"]
matched_on_name = (
    unmatched_after_person_i.drop('author_docid')
    .join(
        pubs_author_affil_yrs_pl.select(cols_to_keep+group_cols),
        on=group_cols,
        how="left"
    )
)

# Combine all results
authors_with_docids_and_years = pl.concat([
    authors_with_docids_and_years.filter(pl.col("orcid").is_not_null()),
    matched_on_person_i.filter(pl.col("person_i").is_not_null()),
    matched_on_name
], how='diagonal').filter(pl.col("producedDateY_i").is_not_null())

# Group by author and collect all author_docid and unique years
authors_with_all_docids_and_years = (
    authors_with_docids_and_years
    .group_by(['author_deduped_id', "full_name_normalized", "orcid"])
    .agg(
        pl.col("first_name_normalized").first(),
        pl.col("last_name_normalized").first(),
        pl.col("author_docid").unique().alias("author_docids"),
        pl.col("producedDateY_i").unique().alias("produced_years")
    )
)

#For each author, retrieve their OpenAlex information ———–—————————————————————————————————————————–————————————————————
#Check columns in works_authorship table
authors_schema = con.execute("""
    SELECT * FROM read_parquet('s3://openalex/authors.parquet')
    LIMIT 0
""").description
authors_columns = [col[0] for col in authors_schema]

#Retrieve those with ORCID
orcid_list = set(authors_with_all_docids_and_years['orcid'].drop_nulls().to_list()[0:10])
placeholders = ", ".join(["?"] * len(orcid_list))

oa_authors_orcid = con.execute(
    f"""
    SELECT id, orcid, display_name, last_known_institution, works_api_url
    FROM read_parquet('s3://openalex/authors.parquet')
    WHERE orcid IN ({placeholders})
    """,
    list(orcid_list)
).pl()


oa_authors_orcid_dict = {}
for orcid in set(authors_with_all_docids_and_years['orcid'].drop_nulls().to_list()):
    print(orcid)
    oa_authors_orcid_dict[orcid] = con.execute(f"""
        SELECT
            id, orcid, display_name, last_known_institution, works_api_url
        FROM read_parquet('s3://openalex/authors.parquet')
        WHERE (orcid = '{orcid}')
    """).pl()

#Retrieve those with full names: match  'display_name' and 'display_name_alternatives'
#Concatenate
#Make sure they are correct: retrieve all their associated institutions
#Retrieve the location of these institutions, and make sure they are in Lyon-Saint Etienne

# all of their publications in the years that they were associated with the FR (with all metadata)
#Check columns in works_authorship table
works_authorships_schema = con.execute("""
    SELECT * FROM read_parquet('s3://openalex/works_authorships.parquet')
    LIMIT 0
""").description
works_authorships_columns = [col[0] for col in works_authorships_schema]

#Retrieve those with ORCID




#Retrieve those with proper first name by full name
#Make sure that they are associated with Lyon, Villeurbanne or Saint Etienne


#Analyze overlap between HAL set and OpenAlex sets

#Subset by topic

#Retrieve abstract

#Retrieve full-text

#Run mordecai on these to retrieve all placenames and associated sentence

#Classify placenames by scale



##########################################################################################################################
# Match by DOI with duckDB
doi_matches = con.execute("""
    SELECT
        h.docid,
        h.doiId_s,
        w.id AS openalex_id,
        w.display_name AS title_oa,
        w.publication_year AS year_oa
    FROM pubs_hal_pl h
    JOIN read_parquet('s3://openalex/works.parquet') w ON h.doiId_s = LOWER(w.doi)
    WHERE h.doiId_s IS NOT NULL AND h.doiId_s != ''
""").pl()

#Get HAL metadata
pubs_hal_df = pd.read_csv(Path(rootdir, "data", "publications_bioeenvis_meta_df.csv"))

pubs_hal_df = pubs_hal_df[pubs_hal_df['producedDateY_i'] >= 2005]
pubs_hal_df["doiId_s"] = pubs_hal_df["doiId_s"].str.lower()

#Get topics
selected_topics_csv = regex_list_files(
    in_dir=datdir,
    in_pattern='openalex_topics_selected_.*[.]csv',
    full_path=True)[-1]

selected_topics_df = pd.read_csv(selected_topics_csv)

#Differentiate pubs with and without doi
with_doi = pubs_hal_df[pubs_hal_df["doiId_s"].notna() & (pubs_hal_df["doiId_s"] != "")]
without_doi = pubs_hal_df[pubs_hal_df["doiId_s"].isna() | (pubs_hal_df["doiId_s"] == "")]

def chunk_list(lst, size=100):
    for i in range(0, len(lst), size):
        yield lst[i:i + size]


con = duckdb.connect()
con.execute("""
    SET s3_endpoint='biosphere-s3.france-bioinformatique.fr';
    SET s3_url_style='path';
    SET s3_use_ssl=true;
""")




institutions_geo_ddb = con.execute("""
    SELECT 
    *
    FROM read_parquet('s3://openalex/works.parquet')
""")

institutions_geo_pl = institutions_geo_ddb.pl()
