import http.server,functools,os
class H(http.server.SimpleHTTPRequestHandler):
    def do_POST(self):
        b=self.rfile.read(int(self.headers['Content-Length'])); n=os.path.basename(self.path)
        if n=='log': open('log.txt','ab').write(b+b'\n')
        else: open('out/'+n,'wb').write(b)
        self.send_response(204); self.end_headers()
    def log_message(self,*a): pass
http.server.ThreadingHTTPServer(('127.0.0.1',4879),functools.partial(H,directory='.')).serve_forever()
