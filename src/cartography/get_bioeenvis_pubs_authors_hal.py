import re

from src.lit_utility_functions import *
from src.set_up import *
from typing import Iterable, List, Dict, Any

import math
from urllib.parse import quote_plus

#HAL vioeenvis: https://hal.science/BIOEENVIS
#List des labos: https://bioeenvis.universite-lyon.fr/laboratoires-et-infrastructures-de-recherche/laboratoires-membres/


#API tips
#To list all searchable fields: https://api.archives-ouvertes.fr/ref/structure/?q=acronym_s:AMPERE&fl=*&wt=json
#restreint la liste des facettes à celles qui commencent par l'identifiant de la structure qui nous intéresse (plus le séparateur _FacetSep_) :
#https://api.archives-ouvertes.fr/search/?q=*%3A*&rows=0&&facet=true&facet.field=structHasAuthId_fs&facet.prefix=148117_FacetSep_
#https://wiki.ccsd.cnrs.fr/wikis/hal/index.php/Requ%C3%AAtes_sur_les_ressources_de_HAL

#HAL fields follow Solr suffix conventions.
#suffix	type
#_s	string
#_t	text (full-text searchable)
#_i	integer
#_dt	date
#_b	boolean
#_fs	multivalued string

HAL_SEARCH = "https://api.archives-ouvertes.fr/search/"
HAL_STRUCTURE = "https://api.archives-ouvertes.fr/ref/structure/"
rows_per_page = 10000

#Lab list
collections_url_list = ['https://cnrs.hal.science/AMPERE/',
'https://hal.inrae.fr/BF2I',
'https://insa-lyon.hal.science/DEEP',
'https://hal.inrae.fr/UMREPIA',
'https://hal.science/EVS_UMR5600',
'https://hal.science/VETAGRO-IVPC',
'https://hal.science/LADEC-2025',
'https://hal.science/LAET',
'https://hal.science/LBBE',
'https://hal.science/BVPAM',
'https://hal.science/LEHNA',
'https://hal.science/ECOMIC',
'https://isara.hal.science/ISARA-LER/',
'https://hal.science/URM-MAP',
'https://hal.univ-lyon2.fr/RADIATIONS',
'https://hal.inrae.fr/REVERSAAL',
'https://hal.inrae.fr/RIVERLY',
'https://hal.science/VETAGRO-USC-1233-RS2GP-RONG-SAUVAGES']

#Collections are findable rather easily, but not directly attached to a given structure
#Issue with acronyms is that they can be associated with multiple structures. Works with most, but not all (LEM, LER)
#So gotta search for their id in https://aurehal.archives-ouvertes.fr/structure/ to be absolutely sure
structure_id_dict = {
'AMPERE': 31070,
'BF2I': [1001919,  9121],
'DEEP': 458977,
'UMR EPIA': [1002382, 92968, 37710],
'EVS': [145345, 1053792, 390864],
'IVPC': [1002418, 507624],
'LADEC': [1673183, 498032],
'LAET': [447422],
'LBBE': [10025, 543494, 543502, 543493, 543539, 543488, 543491, 543489, 543490, 543505, 543506, 543504, 543497, 543499, 543540, 543501,
 543498, 558370, 543541, 543495, 543496],
'BVPAM': 1075130,
'LEHNA': [1071420, 1002322, 1002323, 1002320, 1071422, 1071423, 215697, 1005244, 1002321, 1002324],
"LEM": 1001885,
"LER": 102818,
"MAP": 24483,
"RADIATIONS": [1161860, 572891],
"REVERSAAL": [1002483, 530865],
'RIVERLY': [1002498, 529395],
'RS2GP': [1002192, 491276]
}


# ------------------------------
# Normalize structure dictionary
# ------------------------------
def normalize_structure_ids(struct_dict: Dict[str, Iterable[int] | int]) -> Dict[str, List[int]]:
    out = {}
    for lab, ids in struct_dict.items():
        if isinstance(ids, int):
            out[lab] = [ids]
        else:
            out[lab] = list(ids)
    return out


# ------------------------------
# Fetch structure metadata
# ------------------------------
def fetch_structure_dataframe(struct_ids: List[int],
                              session: requests.Session,
                              batch_size: int = 10000) -> pd.DataFrame:
    """
    Retrieve HAL structure metadata for a list of structure IDs.
    Returns a DataFrame with docid, aliasDocid_i, and parent info.
    """
    fields = [
        "docid",
        "aliasDocid_i",
        "label_s",
        "acronym_s",
        "valid_s",
        "startDate_s",
        "parentDocid_i",
        "parentAcronym_s",
        "parentName_s",
        "parentValid_s"
    ]

    results = []

    for i in range(0, len(struct_ids), batch_size):
        batch = struct_ids[i:i + batch_size]
        query = " OR ".join(f"docid:{sid}" for sid in batch)

        params = {
            "q": query,
            "rows": len(batch),
            "wt": "json",
            "fl": ",".join(fields)
        }

        r = session.get(HAL_STRUCTURE, params=params)
        r.raise_for_status()
        docs = r.json()["response"]["docs"]
        results.extend(docs)

    df = pd.DataFrame(results)

    # Normalize numeric IDs
    if "docid" in df.columns:
        df["docid"] = pd.to_numeric(df["docid"], errors="coerce")
    if "parentDocid_i" in df.columns:
        df["parentDocid_i"] = pd.to_numeric(df["parentDocid_i"], errors="coerce")

    return df

# ------------------------------
# Extract all structure IDs (main + aliases)
# ------------------------------
def extract_all_structure_ids(structure_df: pd.DataFrame) -> List[int]:
    """
    Return a list of all docids and aliases.
    """
    # Explode aliasDocid_i if it exists
    if "aliasDocid_i" in structure_df.columns:
        exploded = structure_df.explode("aliasDocid_i")
        ids = set(exploded["docid"].dropna().astype(int)).union(
            set(exploded["aliasDocid_i"].dropna().astype(int))
        )
    else:
        ids = set(structure_df["docid"].dropna().astype(int))

    return sorted(ids)

#normalize IDs
structure_id_list = normalize_structure_ids(structure_id_dict)

#flatten all IDs
all_ids = [sid for ids in structure_id_list.values() for sid in ids]

#fetch structure metadata
session = requests.Session()
structure_df = fetch_structure_dataframe(all_ids, session)

#get all IDs for publication/author extraction
all_struct_ids = extract_all_structure_ids(structure_df)



########################################################################################################################
# GET PUBLICATIONS
########################################################################################################################
def build_structure_query(struct_ids: List[int]) -> str:
    clauses = [f"labStructId_i:{sid}" for sid in struct_ids]
    clauses += [f"rteamStructId_i:{sid}" for sid in struct_ids]
    return "(" + " OR ".join(clauses) + ")"

#Fetch publications
def fetch_publications_batched(
    struct_ids: list[int],
    session: requests.Session,
    batch_size: int = 20,
    rows_per_page: int = 10000
) -> pd.DataFrame:
    """
    Fetch HAL publications for a list of structure IDs in batches.
    Handles structHasAuthId_fs mapping from structure to author.
    Returns unique publications.
    """
    all_docs = []

    for i in range(0, len(struct_ids), batch_size):
        batch_ids = struct_ids[i:i + batch_size]
        id_bool = " OR ".join(str(id) for id in batch_ids)
        query = f"(rteamStructId_i:({id_bool}) OR labStructId_i:({id_bool}))"

        start = 0
        while True:
            params = {
                "q": query,
                "rows": rows_per_page,
                "start": start,
                "wt": "json",
                "fl": ",".join([
                    "docid",
                    "title_s",
                    "abstract_s",
                    "authIdHal_i",
                    "authFullName_s",
                    "authFirstName_s",
                    "authLastName_s",
                    "structHasAuthId_fs",
                    "labStructId_i",
                    "labStructName_s",
                    "labStructAcronym_s",
                    "producedDateY_i",
                    "journalId_i",
                    "journalTitle_s",
                    "journalPublisher_s",
                    "docType_s",
                    "doiId_s",
                    "pubmedId_s",
                    "wosId_s",
                    "biorxivId_s",
                    "arxivId_s"
                ])
            }

            r = session.get(HAL_SEARCH, params=params)
            r.raise_for_status()
            try:
                data = r.json()
            except ValueError:
                print("Warning: Response is not JSON. Skipping batch.")
                break

            resp = data.get("response", {})
            docs = resp.get("docs", [])
            all_docs.extend(docs)

            start += rows_per_page
            if start >= resp.get("numFound", 0):
                break

    df = pd.DataFrame(all_docs)
    return df.drop_duplicates(subset="docid")


# Build query and fetch publications
publications_df = fetch_publications_batched(struct_ids=all_struct_ids, session=session)

########################################################################################################################
# GET AUTHORS
########################################################################################################################
def extract_author_affiliation(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract unique author-lab pairs from structHasAuthId_fs field.
    Generates a unique_author_id for each distinct HAL author.
    """
    records = []

    pattern = re.compile(
        r"^(?P<struct_id>\d+)_FacetSep_(?P<struct_name>.*?)_JoinSep_(?P<auth_docid>[\d\-]+)_FacetSep_(?P<author_fullname>.+)$"
    )

    for _, row in df.iterrows():
        struct_auth_list = row.get("structHasAuthId_fs", [])
        if not struct_auth_list:
            continue

        for item in struct_auth_list:
            m = pattern.match(item)
            if m:
                records.append({
                    "docid": row.get("docid"),
                    "struct_id": m.group("struct_id"),
                    "struct_name": m.group("struct_name"),
                    "author_docid": m.group("auth_docid"),
                    "author_fullname": m.group("author_fullname")
                })
            else:
                print("Warning: couldn't parse structHasAuthId_fs:", item)

    df_auth_aff = pd.DataFrame(records)
    # Keep only unique pairs per author-lab
    df_auth_aff = df_auth_aff.drop_duplicates(subset=["author_docid", "struct_id"])
    return df_auth_aff

authors_affiliations_df = extract_author_affiliation(publications_df)
authors_affiliations_df_sub = authors_affiliations_df[authors_affiliations_df['struct_id'].isin((str(i) for i in all_struct_ids))]

#For authors actually associated with a person in HAL, retrieve all records for that person
def fetch_basic_authors_batched(docids: list[str], session: requests.Session, batch_size: int = 50) -> pd.DataFrame:
    """
    Fetch basic author info for HAL author docids that do not have a person_i
    (i.e. identifiers like '363342-0').

    Returns basic fields: firstname, lastname, fullname.
    """
    all_records = []

    HAL_AUTHOR_API = "https://api.archives-ouvertes.fr/ref/author"

    for i in range(0, len(docids), batch_size):
        batch = docids[i:i + batch_size]

        query = " OR ".join(batch)
        full_query = f"docid:({query})"

        fl_list = [
            "docid",
            "firstName_s",
            "lastName_s",
            "fullName_s",
            "fullName_sci"
        ]

        params = {
            "q": full_query,
            "fl": ",".join(fl_list),
            "rows": 1000,
            "wt": "json"
        }

        r = session.get(HAL_AUTHOR_API, params=params)
        r.raise_for_status()
        data = r.json()

        docs = data.get("response", {}).get("docs", [])

        for doc in docs:
            all_records.append({
                "docid": doc.get("docid"),
                "first_name": doc.get("firstName_s"),
                "last_name": doc.get("lastName_s"),
                "full_name": doc.get("fullName_s"),
                "full_name_sci": doc.get("fullName_sci")
            })

    return pd.DataFrame(all_records)

def fetch_persons_batched(person_ids: list[int], session: requests.Session, batch_size: int = 50) -> pd.DataFrame:
    """
    Fetch ORCID IDs for a list of HAL person IDs in batches.
    Returns a DataFrame with one row per author form (HAL may return multiple forms per person).
    """
    import pandas as pd

    all_records = []

    HAL_AUTHOR_API = "https://api.archives-ouvertes.fr/ref/author"

    for i in range(0, len(person_ids), batch_size):
        batch = person_ids[i:i + batch_size]
        query = " OR ".join(str(pid) for pid in batch)
        full_query = f"person_i:({query})"

        fl_list = [
            "person_i", "form_i", "docid",
            "firstName_s", "lastName_s",
            "fullName_s", "fullName_sci",
            "label_s", "valid_s",
            "researcheridId_s", "orcidId_s"
        ]

        params = {
            "q": full_query,
            "fl": ",".join(fl_list),
            "rows": 1000,
            "wt": "json"
        }

        r = session.get(HAL_AUTHOR_API, params=params)
        r.raise_for_status()
        data = r.json()

        docs = data.get("response", {}).get("docs", [])

        for doc in docs:
            all_records.append({
                "person_i": doc.get("person_i"),
                "form_i": doc.get("form_i"),
                "first_name": doc.get("firstName_s"),
                "last_name": doc.get("lastName_s"),
                "full_name": doc.get("fullName_s"),
                "full_name_sci": doc.get("fullname_sci"),
                "label": doc.get("label_s"),
                "valid": doc.get("valid_s"),
                "orcid": doc.get("orcidId_s"),
                "researcherid": doc.get("researcheridId_s"),
                "docid": doc.get("docid")
            })

    df = pd.DataFrame(all_records)

    return df


person_id_series= authors_affiliations_df_sub['author_docid'].str.split('-').str[-1].\
    drop_duplicates()
person_id_list = list(person_id_series)
person_id_list.remove('0')

authors_without_person_id_series = authors_affiliations_df_sub[authors_affiliations_df_sub['author_docid'].str.split('-').str[-1]=='0']['author_docid']

author_meta_df = pd.concat([fetch_persons_batched(person_id_list, session, batch_size=50),
                            fetch_basic_authors_batched(list(authors_without_person_id_series), session, batch_size = 50)
                            ])

author_meta_df['orcid'] = author_meta_df['orcid'].apply(
    lambda x: x[0] if isinstance(x, list) and len(x) > 0 else x
)
author_meta_df['researcherid'] = author_meta_df['researcherid'].apply(
    lambda x: x[0] if isinstance(x, list) and len(x) > 0 else x
)

author_meta_df_nodupli = author_meta_df.\
    sort_values(by=['last_name', 'first_name','valid'], ascending=False).\
    drop_duplicates(subset=['full_name', 'person_i', 'orcid'])

########################################################################################################################
#Format and output data
########################################################################################################################
publications_df_sub = publications_df[publications_df['docType_s'].isin(['ART', 'UNDEFINED', 'OUV'])]

author_meta_df_nodupli.to_csv(Path(rootdir, "data", "author_bioeenvis_meta_df.csv"), encoding='utf-8', index=False)
publications_df_sub.to_csv(Path(rootdir, "data", "publications_bioeenvis_meta_df.csv"), encoding='utf-8', index=False)