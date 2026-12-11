"""Request short visual answers from the existing campus backend and keep its raw usage receipts."""
import json

def short_answers(client):
    forward=client.http.open
    def open_request(request,*args,**kwargs):
        body=json.loads(request.data)
        body['enable_thinking']=False
        body['chat_template_kwargs']={'enable_thinking':False}
        request.data=json.dumps(body,ensure_ascii=False).encode('utf-8')
        return forward(request,*args,**kwargs)
    client.http.open=open_request
