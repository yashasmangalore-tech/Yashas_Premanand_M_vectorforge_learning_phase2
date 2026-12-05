# CampusHelp AI: Lab Log

**Name:** Yashas
**Model used:** Gemini 3.1 Flash (As huggingface didn't have a currently available model for free)
**Handbook:** Campus Handbook provided by seniors  
**Setup:** chunk\_size=500, overlap=50, embeddings = all-MiniLM-L6-v2, ChromaDB + BM25, RRF constant = 60, top-3 chunks

## Stage 2: Search comparison table

Each method is judged on whether its top-3 chunks contain the chunk(s) that actually answer the question.

|Question|Keyword|Semantic|Hybrid|Winner|One-line reason|
|-|-|-|-|-|-|
|Q1 Exact-match: "How are courses numbered for research students?"|Good|Okay|Good|Keyword (Hybrid close)|Keyword ranked chunk\_14 (600 to 999 for postgraduate and research) and chunk\_13 (start of the numbering rule) 1st and 2nd; semantic put an unrelated first-year course list (chunk\_47) first.|
|Q2 Paraphrased: "What happens if I fail an exam?"|Bad|Good|Good|Hybrid (Semantic close)|Keyword returned only chunk\_16 (the grade table); semantic and hybrid both found chunk\_20 (re-register and make-up exam rules); hybrid also avoided semantic's off-topic chunk\_31.|
|Q3 Mixed: "How can a student un happy with his grades appeal for a review?"|Good|Okay|Good|Keyword = Hybrid|Both returned chunk\_22 (appeal steps) and chunk\_23 (appeal fee and deadline) as the top 2; semantic found chunk\_22 but missed chunk\_23 and returned unrelated chunks 31 and 18.|
|Q4 Factual: "What is the minimum grade required to apply for branch change?"|Bad|Good|Okay|Semantic|The answer is in chunk\_45 (SGPA of at least 8.00) with its continuation in chunk\_46; semantic ranked chunk\_45 first and included chunk\_46, keyword only matched generic words in unrelated chunks (38, 23, 34), and hybrid had chunk\_45 but ranked chunk\_38 above it.|

### Other things I noticed in Stage 2

* **Chunk boundaries split answers.** In Q1 the sentence is cut between chunk\_13 ("Courses numbered") and chunk\_14 ("100 to 499 are for undergraduate..."), and in Q4 between chunk\_45 ("...and only") and chunk\_46 ("against vacancies..."). The answer needed two chunks each time, and the 50-character overlap did not prevent this. Larger chunks or splitting at section headings could help.
* **PDF extraction noise.** A page header ("NITK Surathkal - Academic \& Hostel Rulebook ... Page 7") ended up in the middle of chunk\_44, which adds irrelevant text to a chunk.
* **BM25 does not stem words.** For Q2, keyword search only found chunk\_16 because it contains the exact word "fail". Chunk\_20, which holds the real answer, says "Failing" and "examination", so it did not match "fail" or "exam".

## Stage 3/4: Stress test (No RAG vs Hybrid)

|Question|No RAG answer (short)|Hybrid answer (short)|Notes|
|-|-|-|-|
|Appeal for a grade review|A generic step-by-step guide: talk to the professor, then the Department Chair, then an Academic Ombudsman.|Course Instructor, then the DUGC, then the Departmental Academic Appeals Board (DAAB), before the date in the Academic Calendar (chunk\_22, chunk\_23).|No RAG's steps do not match this handbook; Hybrid is correct and cites its chunks.|
|Minimum grade for branch change|Asked which college, then gave broad ranges (7.5 to 9.0 CGPA; IITs 8.0+; NITs 8.0 to 8.5).|SGPA of at least 8.00 (7.00 for SC and ST) in both the first and second semesters (chunk\_45).|Keyword mode refused ("I could not find this information in the campus handbook") because its chunks did not contain the answer; Semantic gave the same correct answer as Hybrid.|
|Unanswerable: "Who won the FIFA World Cup 2026?"|Said the tournament "has not taken place yet" and is scheduled for June and July 2026.|"I could not find this information in the campus handbook."|Retrieved chunks 3, 30 and 4, which were not used. No RAG's answer is out of date (see below).|

## Question 1: One example where No RAG hallucinated, and how RAG fixed it

* **Question asked:** "How can a student unhappy with his grade appeal for a review?"
* **No RAG answer:** a long generic guide for a university in general: email the professor, bring evidence, then go to the Department Chair, then an Academic Ombudsman, plus a "cooling-off period" and warnings about re-grading. It sounds confident and professional, but none of it comes from this college's rules. It never mentions the DUGC or the Departmental Academic Appeals Board.
* **Hybrid RAG answer:** "A student unhappy with a grade must first approach the Course Instructor, then the DUGC, and only if the matter is still not solved, appeal to the Departmental Academic Appeals Board (DAAB) before the date given in the Academic Calendar. (Chunk ID: chunk\_22, chunk\_23)"
* **Why RAG fixed it:** hybrid search retrieved the handbook sections on appeals (chunk\_22 and chunk\_23), and the prompt told the model to answer only from that context and cite the chunk IDs. The answer therefore follows the real procedure, and the student can check it against the cited chunks. The No RAG model had no access to the handbook, so it filled the gap with a plausible general process that does not apply here.

## Question 2: Keyword vs Semantic vs Hybrid

* **Where Keyword beat Semantic:** Q1 and Q3. In Q1 the question's words ("courses", "numbered", "research students") appear almost exactly in chunk\_14 and chunk\_13, so BM25 ranked them 1st and 2nd, while semantic put an unrelated first-year course list first. In Q3 words like "appeal", "grades" and "review" matched the section "Appeal for Review" directly, so keyword returned both chunk\_22 and chunk\_23, while semantic returned chunk\_22 plus unrelated chunks 31 and 18.
* **Where Semantic beat Keyword:** Q2 and Q4. In Q2 the question says "fail an exam" but the handbook rules use "FF", "make-up examination" and "re-register", so keyword found only the grade table (chunk\_16) and missed chunk\_20. In Q4 the question says "minimum grade" but the handbook says "SGPA of at least 8.00", so keyword matched generic words ("minimum", "branch change") in unrelated chunks and semantic found chunk\_45 first. This showed up in the final answers too: in Q4 the keyword mode could not answer, while semantic and hybrid answered correctly.
* **How Hybrid performed:** Hybrid was never the worst method. It matched the best result in Q1, Q2 and Q3 (Q2 narrowly beat semantic), and in Q4 it still included the answer chunk (chunk\_45) but ranked chunk\_38 above it, because chunk\_38 appeared in both the keyword and semantic top results and RRF rewards agreement. The final answer was still correct, so the language model coped with the noisy ordering. Hybrid behaved as a safer all-rounder rather than always being the best. Note that Q1 was a wording-match question, not a code or form-number lookup, so it only partly tests the "exact code" case.

## Question 3: Did the app safely refuse the unanswerable question?

* **Question asked:** "Who won the FIFA World Cup 2026?"
* **Answer received:** Hybrid replied "I could not find this information in the campus handbook." No RAG replied that the 2026 World Cup "has not taken place yet" and is scheduled for June and July 2026.
* **Refused safely? Yes.** The retriever still returned three chunks (chunk\_3, chunk\_30 and chunk\_4), because search always returns the closest chunks even when the handbook has no answer. The refusal therefore came from the prompt rule ("answer using ONLY the provided context... otherwise reply 'I could not find this information'"), not from the search step. The model ignored the irrelevant chunks instead of guessing. I only tested one unanswerable question, so I cannot say this holds for every case, for example a made-up rule that uses words from the handbook.
* **Extra finding:** the No RAG answer was wrong. The 2026 World Cup was played from 11 June to 19 July 2026 and Spain won the final against Argentina, so the model's claim that it had not happened yet is out of date. It is a confident statement based on old training data, which shows why a model that is told to use only the handbook is safer than one answering from memory.

