<h2>실행 방법</h2>

<ol>
  <li>
    데이터셋 활용을 위해 Natural Questions 저장소를 클론합니다.
    <pre><code>git clone https://github.com/google-research-datasets/natural-questions.git</code></pre>
  </li>

  <li>
    예시로 활용할 데이터셋 다운로드를 위해 ToTTo 저장소를 클론합니다.
    <pre><code>git clone https://github.com/google-research-datasets/ToTTo.git</code></pre>
  </li>

  <li>
    재순위화(reranking) 과정에서 RankGPT를 활용하기 위해 RankGPT 저장소를 클론합니다.
    <pre><code>git clone https://github.com/sunnweiwei/RankGPT.git</code></pre>

    이후 <code>RankGPT</code> 내부의 <code>rank_gpt.py</code> 파일을 제출물의
    <code>rank_gpt.py</code>로 교체(대체)합니다.
    <pre><code># 예시 (경로는 프로젝트 구조에 맞게 조정)
cp ./rank_gpt.py ./RankGPT/rank_gpt.py</code></pre>
  </li>

  <li>
    마지막으로 제출물의 <code>nq_table_retrieval.py</code>를 실행합니다.
    실행 전 OpenAI API Key를 입력해야 합니다.
    <br/><br/>
    <b>API Key 설정 예시</b>
    <pre><code># Linux / macOS
export OPENAI_API_KEY="YOUR_API_KEY"

# Windows (PowerShell)
$env:OPENAI_API_KEY="YOUR_API_KEY"</code></pre>

    <b>실행 명령</b>
    <pre><code>python nq_table_retrieval.py --rerank_method desc_method</code></pre>

    <p style="margin-top: 8px;">
      <code>--rerank_method</code>는 다양한 형태의 표 입력을 활용할 수 있으며,
      제안 방법은 <code>desc_method</code>를 사용하는 방식입니다.
    </p>
  </li>
</ol>

<hr/>

<p>
  참고 링크:
  <a href="https://github.com/google-research-datasets/natural-questions" target="_blank" rel="noopener noreferrer">Natural Questions</a>,
  <a href="https://github.com/google-research-datasets/ToTTo" target="_blank" rel="noopener noreferrer">ToTTo</a>,
  <a href="https://github.com/sunnweiwei/RankGPT" target="_blank" rel="noopener noreferrer">RankGPT</a>
</p>
