from kiteconnect import KiteConnect

api_key = "ares1qt5f4hkdznw"
api_secret = "1mi48ajrwtlm7hbzrgvyxtprgx3nmhof"
request_token = '0UDpKv6nVtsxCEaE570DcEhDVRVyQouC'

kite = KiteConnect(api_key=api_key)
data = kite.generate_session(request_token, api_secret=api_secret)
print(data["access_token"])
