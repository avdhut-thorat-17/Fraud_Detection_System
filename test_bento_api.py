import bentoml
from pydantic import BaseModel

class Txn(BaseModel):
    id: str

@bentoml.service(name="test_svc")
class MyService:
    @bentoml.api
    def predict(self, t: Txn) -> str:
        return "ok"
