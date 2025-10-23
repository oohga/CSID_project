import os
from flask import Flask, request, jsonify
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore # Chroma 대신 Pinecone
from langchain.prompts import ChatPromptTemplate
from langchain.schema.runnable import RunnablePassthrough
from langchain.schema.output_parser import StrOutputParser
from dotenv import load_dotenv

load_dotenv() 

# 0. (필수) 환경 변수 확인 (Vercel 대시보드에서 설정해야 함)
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")
PINECONE_INDEX_NAME = "hscode-rag" # 1단계에서 만든 Index 이름

if not OPENAI_API_KEY or not PINECONE_API_KEY:
    print("Error: OPENAI_API_KEY, PINECONE_API_KEY가 Vercel 환경변수에 설정되어야 합니다.")

# 1. Flask 앱(서버) 준비
app = Flask(__name__)

# 2. RAG '참고서'와 '뇌' 준비
try:
    embeddings = OpenAIEmbeddings()
    
    # (중요!) 로컬 DB를 읽는 대신, Pinecone에 연결하여 기존 Index를 불러옵니다.
    vectorstore = PineconeVectorStore.from_existing_index(
        index_name=PINECONE_INDEX_NAME,
        embedding=embeddings
    )
    
    # '참고서(DB)'에서 내용 검색기(Retriever) 준비
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # '뇌(LLM)' 준비
    llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0)

    # '프롬프트(명령서)' 준비
    template = """
    당신은 HS Code 분류 전문가입니다.
    제시된 '문맥(Context)' 정보만을 사용하여 사용자의 '질문(Question)'에 대해 가장 적절한 HS Code와 분류 이유를 답변해주세요.
    문맥에 관련 정보가 없으면 "관련 정보를 찾을 수 없습니다."라고 답변하세요.

    [문맥(Context)]
    {context}

    [질문(Question)]
    {question}

    [답변]
    """
    prompt = ChatPromptTemplate.from_template(template)

    # 검색된 '문맥'을 예쁘게 정리하는 함수
    def format_docs(docs):
        return "\n\n".join(f"[참고 자료: {doc.metadata.get('source', 'N/A')}]\n{doc.page_content}" for doc in docs)

    # 3. RAG 체인(시스템) 완성
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    print("RAG (Pinecone) 시스템이 성공적으로 준비되었습니다.")

except Exception as e:
    print(f"RAG 시스템 초기화 중 오류 발생: {e}")
    rag_chain = None

# 4. 카카오톡이 '호출'할 URL(주소)
@app.route('/kakaobot_skill', methods=['POST'])
def kakaobot_skill():
    # ... (이하 카카오 요청/응답 처리 부분은 이전 코드와 동일합니다) ...
    # (try-except, rag_chain.invoke, jsonify 등)
    if rag_chain is None:
        return jsonify({
            "version": "2.0",
            "template": {
                "outputs": [{"simpleText": {"text": "죄송합니다. 시스템 초기화에 실패하여 답변할 수 없습니다."}}]
            }
        })
        
    try:
        kakao_request = request.json
        user_query = kakao_request['userRequest']['utterance']
        rag_answer = rag_chain.invoke(user_query)
        
        response_data = {
            "version": "2.0",
            "template": {
                "outputs": [{"simpleText": {"text": rag_answer}}]
            }
        }
        return jsonify(response_data)
    
    except Exception as e:
        print(f"오류 발생: {e}")
        return jsonify({
            "version": "2.0",
            "template": {
                "outputs": [{"simpleText": {"text": f"처리 중 오류가 발생했습니다: {e}"}}]
            }
        })