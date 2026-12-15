  D1. LangSmith tracing. FACTORY.md asks that every call be traced in LangSmith. The workspace's monthly trace limit
      (5,929) was already used up when v4 started, so LangSmith rejected the v4 traces (HTTP 429) for the agent
      episodes and the judge calls. The calls themselves went through the gateway as specified and every raw episode
      and judge answer is saved in traces_identity_v4/ and judged_identity_v4/. No setting was changed.
  D2. None in design, seeds, episode counts, matching, views, judge, metrics or analysis script: stage A gave 79
      identity faults (>= 60), so the extension rule was not used; all 79 were judged (<= 90); all 954 judge calls were
      answered; the scripts' sha256 values are those recorded in the pre-registration.
  D3. Renderer (found 2026-11-12, after all judging). The view renderer put only one of the other candidate
      accounts into the redaction inventory, so in the four-candidate scenario two candidates' addresses stayed
      readable in token views. The paper reports the answers as registered; identity_privacy_v5.py fixed the renderer
      (373 of 1,608 episodes changed) and 152 affected trace-views were re-judged (identity_v5_rerender_report.txt).
      The primary test is unchanged (+15.2 points, 13 to 1, p = 0.0018 before and after).
