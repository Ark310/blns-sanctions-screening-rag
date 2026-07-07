import os
import re
import json
import random
import pyodbc
import pandas as pd
from collections import Counter

# ── Configuration ─────────────────────────────────────────────────────────────
CONN_STR = (
    'DRIVER={ODBC Driver 17 for SQL Server};'
    'SERVER=YOUR_SQL_SERVER;'
    'DATABASE=YOUR_DATABASE;'
    'Trusted_Connection=yes;'
)
OUTPUT_FILE = r'C:\KYCTraining\data\kyc_training_data.json'

# ── Connect and read ──────────────────────────────────────────────────────────
print('Connecting to SQL Server...')
conn = pyodbc.connect(CONN_STR)

query = '''
    SELECT
        INPUT_FIELDS,
        INPUT_FIELDS_VALUE,
        ENTITY_SCORE,
        ENTITY_NAME,
        BEST_NAME,
        FULL_NAME,
        SCORE,
        FILE_NAME,
        PARSED_LISTING,
        LISTING,
        IS_AUTO_FALSE,
        IS_MANUAL_FALSE,
        IS_WHITE_LIST,
        IS_NON_MATCH,
        FALSE_POSITIVE,
        ACCEPTED,
        NOT_SURE,
        [MATCH],
        REMARKS
    FROM SCREENING_RESULTS
    WHERE
        (MATCH=1 OR ACCEPTED=1 OR IS_MANUAL_FALSE=1 OR IS_AUTO_FALSE=1
         OR IS_WHITE_LIST=1 OR IS_NON_MATCH=1 OR FALSE_POSITIVE=1 OR NOT_SURE=1)
        AND INPUT_FIELDS_VALUE IS NOT NULL
        AND LEN(INPUT_FIELDS_VALUE) > 1
    ORDER BY
        -- True Hits come first before anything else
        CASE WHEN MATCH=1 OR ACCEPTED=1 THEN 0
             WHEN IS_MANUAL_FALSE=1 THEN 1
             ELSE 2 END,
        CREATED_ON DESC
'''

print('Reading records from SCREENING_RESULTS...')
df = pd.read_sql(query, conn)
conn.close()
print(f'Loaded {len(df):,} labelled records')

# ── Helper functions ──────────────────────────────────────────────────────────
def get_label(row):
    if row.get('MATCH') == 1 or row.get('ACCEPTED') == 1:
        return 'True Hit'
    if row.get('NOT_SURE') == 1:
        return 'Needs Review'
    if (row.get('IS_MANUAL_FALSE') == 1 or row.get('IS_AUTO_FALSE') == 1 or
        row.get('IS_WHITE_LIST') == 1 or row.get('IS_NON_MATCH') == 1 or
        row.get('FALSE_POSITIVE') == 1):
        return 'False Positive'
    return None

def safe(val, default='Not provided'):
    if val is None or (isinstance(val, float) and str(val) == 'nan'):
        return default
    s = str(val).strip()
    return s if s else default

def safe_score(val):
    if val is None or (isinstance(val, float) and str(val) == 'nan'):
        return 'Not scored'
    s = str(val).strip()
    if s in ['-1', '', 'None', 'nan']:
        return 'Not scored'
    return s

def clean_listing(listing_text):
    if not listing_text or len(listing_text) < 10:
        return ''
    text = re.sub(r'http\S+', '', listing_text)
    text = re.sub(r'AKA Listing.*', '', text, flags=re.DOTALL)
    text = re.sub(r'Address Type:.*?(?=\n\n|\Z)', '', text, flags=re.DOTALL)
    text = re.sub(r'Other: Link.*?\n', '', text)
    text = re.sub(r'Other: Sources.*?\n', '', text)
    text = re.sub(r'\n{3,}', '\n\n', text).strip()
    if len(text) > 400:
        text = text[:400] + '...'
    return text

def extract_reason(listing_raw):
    match = re.search(r'Reason:\s*(.+?)(?:\n|$)', listing_raw)
    return match.group(1).strip() if match else ''

def is_test_record(remarks_text):
    remarks_lower = remarks_text.lower()
    test_words = [
        'test', 'audit', 'internal match', 'no deal attached',
        'watchlist screening', 'ofac test', 'for regulators',
        'for auditors', 'aml audit'
    ]
    return any(word in remarks_lower for word in test_words)

def clean_reason(remarks_text, label):
    # Fix confusing remarks that contradict the label
    confusing_phrases = [
        'false positive ruled out',
        'fp ruled out',
        'not a false positive',
        'ruled out false positive',
    ]
    is_confusing = any(phrase in remarks_text.lower() for phrase in confusing_phrases)

    if len(remarks_text) > 10 and not is_confusing:
        return remarks_text
    else:
        return f'Analyst reviewed all available information and confirmed this as {label}.'

# ── Format records ────────────────────────────────────────────────────────────
seen_pairs       = set()
training_data    = []
skipped_dup      = 0
skipped_conflict = 0
skipped_no_label = 0
fixed_confusing  = 0

print('Formatting training pairs...')

for idx, (_, row) in enumerate(df.iterrows()):

    if idx % 100000 == 0 and idx > 0:
        print(f'  Processed {idx:,} records, {len(training_data):,} pairs so far...')

    remarks_text = safe(row['REMARKS'], '')
    is_hit = row.get('MATCH') == 1 or row.get('ACCEPTED') == 1
    is_fp  = row.get('IS_MANUAL_FALSE') == 1 or row.get('FALSE_POSITIVE') == 1

    # Skip only test/audit records that are contradictory
    if is_hit and is_fp and is_test_record(remarks_text):
        skipped_conflict += 1
        continue

    label = get_label(row)
    if not label:
        skipped_no_label += 1
        continue

    # Deduplicate — True Hits come first due to ORDER BY
    # so first occurrence of input+entity pair is always the True Hit
    input_val = safe(row['INPUT_FIELDS_VALUE']).lower().strip()
    full_name = safe(row['FULL_NAME']).lower().strip()
    dedup_key = f"{input_val}||{full_name}"
    if dedup_key in seen_pairs:
        skipped_dup += 1
        continue
    seen_pairs.add(dedup_key)

    # Extract all fields
    input_name    = safe(row['INPUT_FIELDS_VALUE'])
    input_fields  = safe(row['INPUT_FIELDS'], 'Name')
    entity_name   = safe(row['ENTITY_NAME'])
    best_name     = safe(row['BEST_NAME'])
    full_name_d   = safe(row['FULL_NAME'])
    score         = safe_score(row['SCORE'])
    entity_score  = safe_score(row['ENTITY_SCORE'])
    file_name     = safe(row['FILE_NAME'], 'Unknown list')

    parsed        = safe(row['PARSED_LISTING'], '')
    raw           = safe(row['LISTING'], '')
    listing_raw   = parsed if len(parsed) > 10 else raw
    listing_clean = clean_listing(listing_raw)
    reason_from_listing = extract_reason(listing_raw)

    # Entity display fallback chain
    entity_display = full_name_d
    if entity_display == 'Not provided' and best_name != 'Not provided':
        entity_display = best_name
    elif entity_display == 'Not provided':
        entity_display = entity_name

    # Clean the reason
    original_remarks = remarks_text
    reason = clean_reason(remarks_text, label)
    if reason != original_remarks and len(original_remarks) > 10:
        fixed_confusing += 1

    # ── Build prompt ──────────────────────────────────────────────────────────
    prompt_lines = [
        'You are a KYC compliance assistant.',
        'Evaluate this sanction list match and provide a structured verdict.',
        '',
        f'SCREENED FIELDS: {input_fields}',
        f'INPUT VALUE: {input_name}',
        '',
        'SANCTION LIST MATCH:',
        f'  Entity name: {entity_name}',
    ]

    if best_name != 'Not provided' and best_name.lower() != entity_name.lower():
        prompt_lines.append(f'  Best matching name: {best_name}')

    if full_name_d != 'Not provided' and full_name_d.lower() != entity_name.lower():
        prompt_lines.append(f'  Full name on list: {full_name_d}')

    prompt_lines.append(f'  Match score: {score}')

    if entity_score != 'Not scored':
        prompt_lines.append(f'  Entity score: {entity_score}')

    prompt_lines.append(f'  Source list: {file_name}')

    if reason_from_listing:
        prompt_lines.append(f'  Sanction reason: {reason_from_listing}')

    if listing_clean:
        prompt_lines.append(f'  Additional context: {listing_clean}')

    prompt_lines += [
        '',
        'Provide:',
        'VERDICT: [True Hit / False Positive / Needs Review]',
        'CONFIDENCE: [High / Medium / Low]',
        'REASON: [2-3 sentence explanation]',
        'SUMMARY: [Professional paragraph for the compliance officer]',
    ]

    prompt = '\n'.join(prompt_lines)

    # ── Build response ────────────────────────────────────────────────────────
    response = (
        f'VERDICT: {label}\n\n'
        f'CONFIDENCE: High\n\n'
        f'REASON: {reason}\n\n'
        f'SUMMARY: The submitted value "{input_name}" was screened against the '
        f'sanction list and matched against "{entity_display}" '
        f'(source: {file_name}, score: {score}). '
        f'Following analyst review this case is classified as {label}. '
        f'{reason} This determination has been recorded for audit purposes.'
    )

    training_data.append({'prompt': prompt, 'response': response})

# ── Results ───────────────────────────────────────────────────────────────────
print(f'\nResults:')
print(f'  Training pairs created  : {len(training_data):,}')
print(f'  Skipped duplicates      : {skipped_dup:,}')
print(f'  Skipped test/audit      : {skipped_conflict}')
print(f'  Skipped no label        : {skipped_no_label}')
print(f'  Fixed confusing remarks : {fixed_confusing}')

label_counts = Counter()
for item in training_data:
    verdict = item['response'].split('\n')[0].replace('VERDICT: ', '')
    label_counts[verdict] += 1

print(f'\nLabel distribution after deduplication:')
for lbl, count in label_counts.most_common():
    print(f'  {lbl}: {count:,} ({count/len(training_data)*100:.1f}%)')

# ── Smart sampling ────────────────────────────────────────────────────────────
print('\nSampling balanced training set...')
random.seed(42)

true_hits       = [r for r in training_data if 'True Hit'       in r['response']]
false_positives = [r for r in training_data if 'False Positive' in r['response']]
needs_review    = [r for r in training_data if 'Needs Review'   in r['response']]

print(f'\nBefore sampling:')
print(f'  True Hits available       : {len(true_hits):,}')
print(f'  False Positives available : {len(false_positives):,}')
print(f'  Needs Review available    : {len(needs_review):,}')

target_true_hits = min(len(true_hits),       80000)
target_fp        = min(len(false_positives), 120000)

true_hits_sampled = random.sample(true_hits,       target_true_hits)
fp_sampled        = random.sample(false_positives, target_fp)
final_data        = true_hits_sampled + fp_sampled + needs_review
random.shuffle(final_data)

print(f'\nFinal training set:')
print(f'  True Hits       : {len(true_hits_sampled):,}')
print(f'  False Positives : {len(fp_sampled):,}')
print(f'  Needs Review    : {len(needs_review):,}')
print(f'  Total           : {len(final_data):,}')
print(f'  Expected training time on RTX 5060 Ti 8GB: 6-8 hours')

# ── Show sample ───────────────────────────────────────────────────────────────
print('\n--- Sample True Hit prompt ---')
true_hit_sample = next(r for r in final_data if 'True Hit' in r['response'])
print(true_hit_sample['prompt'])
print('\n--- Sample True Hit response ---')
print(true_hit_sample['response'])

print('\n--- Sample False Positive prompt ---')
fp_sample = next(r for r in final_data if 'False Positive' in r['response'])
print(fp_sample['prompt'])
print('\n--- Sample False Positive response ---')
print(fp_sample['response'])

# ── Save ──────────────────────────────────────────────────────────────────────
print(f'\nSaving to {OUTPUT_FILE}...')
os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
    json.dump(final_data, f, indent=2, ensure_ascii=False)

size_mb = os.path.getsize(OUTPUT_FILE) / 1024 / 1024
print(f'\nDone! File size: {size_mb:.1f} MB')
print('\nNext step: run validate_data.py')