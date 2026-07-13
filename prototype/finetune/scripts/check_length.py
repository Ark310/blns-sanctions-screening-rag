import json

with open(r'C:\path\to\KYCTraining\data\kyc_training_data.json', encoding='utf-8') as f:
    data = json.load(f)

# Check prompt lengths
lengths = [len(item['prompt']) for item in data]
print(f'Total records: {len(data):,}')
print(f'Shortest prompt: {min(lengths):,} chars')
print(f'Longest prompt: {max(lengths):,} chars')
print(f'Average prompt: {sum(lengths)//len(lengths):,} chars')
print(f'\nSample prompt (record 0):')
print(data[0]['prompt'])
print(f'\nSample response (record 0):')
print(data[0]['response'])