import httpx
resp = httpx.post("http://localhost:3000/predict", json={
    'transaction_id': '123',
    'amount': 100.0,
    'category': 'misc_net'
})
print("STATUS", resp.status_code)
print("BODY", resp.text)
