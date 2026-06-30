from lit_utility_functions import *
from set_up import *
from rapidfuzz import fuzz
from tqdm import tqdm  # For progress bars

from concurrent.futures import ThreadPoolExecutor, as_completed

#HAL Bioeenvis: https://hal.science/BIOEENVIS
#List des labos: https://bioeenvis.universite-lyon.fr/laboratoires-et-infrastructures-de-recherche/laboratoires-membres/

pyalex.config.max_retries = 5
pyalex.config.retry_backoff_factor = 0.5
pyalex.config.email = "mathis.messager@mail.mcgill.ca"
pyalex.config.api_key = str(Path(rootdir, 'openalex_key.txt').read_text())

#Get HAL metadata
authors_hal_df = pd.read_csv(Path(rootdir, "data", "author_bioeenvis_meta_df.csv"))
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

def query_openalex_doi_batch(dois):
    doi_string = "|".join(dois)
    query = Works().filter(doi=doi_string)

    rows = []
    for page in query.paginate(per_page=200):
        print('try')
        for w in page:
            doi = w.get("doi")
            if doi:
                doi = doi.replace("https://doi.org/", "")
            rows.append({
                "openalex_id": w.get("id"),
                "doiId_s": doi,
                "title_oa": w.get("display_name"),
                "year_oa": w.get("publication_year")
            })

    return rows

doi_list = with_doi["doiId_s"].tolist()

all_results = []

for batch in chunk_list(doi_list, 5):
    print(batch)
    res = query_openalex_doi_batch(batch)
    all_results.extend(res)

doi_matches = pd.DataFrame(all_results)
doi_matches_nodupli = doi_matches.drop_duplicates(subset=["openalex_id", "doiId_s"])


pubs_hal_df_matched = pubs_hal_df.merge(
    doi_matches_nodupli[["doiId_s","openalex_id","title_oa","year_oa"]],
    on="doiId_s",
    how="left"
)

########################################################################################################################
# Try to match those without a valid DOI
########################################################################################################################
df_unmatched = pubs_hal_df_matched[pubs_hal_df_matched ["openalex_id"].isna()]

def match_title_record(row):
    title = row["title_s"]
    #year = row["producedDateY_i"]

    try:
        query = Works().search(title)
        #if pd.notna(year):
        #    query = query.filter(publication_year=year)
        results = query.get(per_page=5)
        best = None
        best_score = 0

        for w in results:
            oa_title = w["display_name"]
            if w.get("primary_location") and w["primary_location"].get("source"):
                oa_journal = w["primary_location"]["source"]["display_name"]
            title_score = fuzz.ratio(title.lower(), oa_title.lower())

        if title_score >= 90:
            print(f"{w['display_name']} - score: {title_score}")
            return {
                "docid": row["docid"],
                "openalex_id": w["id"],
                "matched_title": w["display_name"],
                "matched_journal": oa_journal,
                "title_score": title_score
            }

    except Exception:
        pass

    return None

no_doi_match_results = []
for r in tqdm(df_unmatched.to_dict("records"), desc=f"Translating from english with Google"):
    match_res = match_title_record(r)
    if res:
        no_doi_match_results.append(match_res)

#MAX_WORKERS = 8   # safe for OpenAlex API
#with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
#    futures = [executor.submit(match_title_record, r) for r in records]
#    for future in as_completed(futures):
#        res = future.result()
#        if res:
#            results.append(res)

title_matches = pd.DataFrame(results)

df_final = df_unmatched.merge(
    title_matches[["docid","openalex_id"]],
    on="docid",
    how="left"
)

still_unmatched = df_final[df_final["openalex_id"].isna()]


#######################################################################################################################
########################################################################################################################


# Initialize a set to keep track of all unique record IDs encountered across all searches.
verbose = True
n_max = 5000000
# n_max doesn't affect access speed per record (tried 10k, 50k, 100k)

# Iterate topics id
for topic_id in selected_topics_df['id_nourl']:
    print(f'Processing topic ID #{topic_id}')
    oalex_records_pkl = os.path.join(datdir, 'all_envsci', f"oalex_records_global_search__topic_{topic_id}.pkl")

    if not os.path.exists(oalex_records_pkl):
        start_time = time.time()

        oa_works_query = Works(). \
            filter(type='article', language='en'). \
            filter(topics={"id": topic_id}). \
            select(["id", "cited_by_count", "is_retracted", "publication_year", "topics"])

        # Print the generated OpenAlex API query URL for debugging.
        w_count = oa_works_query.count()
        if verbose:
            print(w_count)

        # --- Paginate and Retrieve Records ---
        # Use pagination to retrieve results efficiently.
        # The paginate method returns an iterator yielding lists of records (one list per page).
        page_size = min([n_max, 200]) if n_max is not None else 200
        pages_iterator = oa_works_query.paginate(per_page=page_size, n_max=n_max)

        # Flatten the lists of records from each page into a single list
        retrieved_recs = list(itertools.chain(*pages_iterator))

        # Serialize records
        if len(retrieved_recs) > 0:
            with open(oalex_records_pkl, 'wb') as f:
                pickle.dump(retrieved_recs, f)

        # Total time for this topic ID
        total_time = time.time() - start_time
        print(
            f"Total retrieval and writing time for topic {topic_id}: {total_time:.2f} seconds. That is: {np.round(min([w_count, n_max] / total_time))} records per second \n")

