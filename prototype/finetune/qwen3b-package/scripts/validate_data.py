import json
from pathlib import Path
from collections import Counter

print('Loading training data...')
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_ROOT / 'data' / 'kyc_training_data.json'
print(f'Data file: {DATA_FILE}')
with open(DATA_FILE, encoding='utf-8') as f:
    data = json.load(f)

print(f'Total training pairs: {len(data):,}')

# Check label distribution
label_counts = Counter()
for item in data:
    verdict = item['response'].split('\n')[0].replace('VERDICT: ', '')
    label_counts[verdict] += 1

print(f'\nLabel distribution:')
for lbl, count in label_counts.most_common():
    print(f'  {lbl}: {count:,} ({count/len(data)*100:.1f}%)')

# Check for issues
print('\nChecking for data issues...')
issues = 0
for i, item in enumerate(data):
    if len(item['prompt']) < 80:
        print(f'WARNING {i}: prompt too short')
        issues += 1
    if 'VERDICT:' not in item['response']:
        print(f'WARNING {i}: missing VERDICT')
        issues += 1
    if len(item['response']) < 50:
        print(f'WARNING {i}: response too short')
        issues += 1

# Check prompt and response lengths
prompt_lengths  = [len(item['prompt'])   for item in data]
response_lengths = [len(item['response']) for item in data]

print(f'\nPrompt length:')
print(f'  Min    : {min(prompt_lengths):,} chars')
print(f'  Max    : {max(prompt_lengths):,} chars')
print(f'  Average: {sum(prompt_lengths)//len(prompt_lengths):,} chars')

print(f'\nResponse length:')
print(f'  Min    : {min(response_lengths):,} chars')
print(f'  Max    : {max(response_lengths):,} chars')
print(f'  Average: {sum(response_lengths)//len(response_lengths):,} chars')

if issues == 0:
    print(f'\nValidation PASSED — {len(data):,} records ready for fine-tuning')
else:
    print(f'\n{issues} issues found — review before proceeding')