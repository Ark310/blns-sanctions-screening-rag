import pyodbc

# ── Update these two values ───────────────────────────────────────────────────
SERVER = 'YOUR_SQL_SERVER'      # your server name from SSMS
DATABASE = 'LLM'     # your database name from SSMS
# ─────────────────────────────────────────────────────────────────────────────

conn_str = (
    f'DRIVER={{ODBC Driver 17 for SQL Server}};'
    f'SERVER={SERVER};'
    f'DATABASE={DATABASE};'
    f'Trusted_Connection=yes;'
)

print('Connecting to SQL Server...')
print(f'Server:   {SERVER}')
print(f'Database: {DATABASE}')

try:
    conn = pyodbc.connect(conn_str, timeout=10)
    cursor = conn.cursor()

    cursor.execute('SELECT @@SERVERNAME')
    row = cursor.fetchone()
    print(f'\nConnected successfully!')
    print(f'Server name: {row[0]}')

    cursor.execute('SELECT COUNT(*) FROM SCREENING_RESULTS')
    total = cursor.fetchone()[0]
    print(f'Total records: {total:,}')

    cursor.execute('''
        SELECT COUNT(*) FROM SCREENING_RESULTS
        WHERE MATCH=1 OR ACCEPTED=1 OR IS_MANUAL_FALSE=1
           OR IS_AUTO_FALSE=1 OR FALSE_POSITIVE=1
           OR IS_WHITE_LIST=1 OR IS_NON_MATCH=1 OR NOT_SURE=1
    ''')
    labelled = cursor.fetchone()[0]
    print(f'Labelled records: {labelled:,}')

    conn.close()
    print('\nAll tests passed!')

except pyodbc.Error as e:
    print(f'\nConnection FAILED: {e}')
    print('\nCommon fixes:')
    print('  1. Check server name is exactly correct')
    print('  2. Check database name is exactly correct')
    print('  3. Make sure SQL Server is running')
    print('  4. Try SQL auth instead of Windows auth')