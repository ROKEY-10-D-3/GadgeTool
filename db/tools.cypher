// 공구, 소재, 작업과 별명. 내용을 추가할 때 이 파일을 고치고 다시 실행한다.
// 여러 번 실행해도 중복되지 않는다. 여기서 지운 줄은 DB에서 따로 지워야 한다.
//
// 실행 (저장소 루트에서):
//   set -a; source .env; set +a
//   docker exec -i -e NEO4J_USERNAME=neo4j -e NEO4J_PASSWORD gadgetool-neo4j cypher-shell < db/tools.cypher

CREATE CONSTRAINT tool_name IF NOT EXISTS FOR (t:Tool) REQUIRE t.name IS UNIQUE;
CREATE CONSTRAINT alias_text IF NOT EXISTS FOR (a:Alias) REQUIRE a.text IS UNIQUE;
CREATE CONSTRAINT material_name IF NOT EXISTS FOR (m:Material) REQUIRE m.name IS UNIQUE;
CREATE CONSTRAINT action_name IF NOT EXISTS FOR (c:Action) REQUIRE c.name IS UNIQUE;
CREATE CONSTRAINT job_name IF NOT EXISTS FOR (j:Job) REQUIRE j.name IS UNIQUE;

// 공구

UNWIND [
  {tool: 'hammer',        aliases: ['망치', '해머', '장도리', '망취']},
  {tool: 'cutter',        aliases: ['커터칼', '커터', '칼']},
  {tool: 'ruler',         aliases: ['쇠자']},  // '자'는 짧아서 잘못 인식하기 쉬워 넣지 않는다
  {tool: 'screwdriver',   aliases: ['드라이버', '도라이바']},
  {tool: 'monkey_wrench', kind: 'monkey_wrench', ko: '검은 몽키', aliases: ['몽키', '몽키렌치', '몽키스패너', '검은몽키', '멍키', '몽끼']},
  {tool: 'monkey_wrench_blue', kind: 'monkey_wrench', ko: '파란 몽키', aliases: ['몽키', '몽키렌치', '몽키스패너', '파란몽키', '파란색몽키', '멍키', '몽끼']},
  {tool: 'wrench',        aliases: ['렌치', '스패너', '렌찌']},
  {tool: 'file',          aliases: ['쇠줄']},  // '줄'은 "망치 줄래"와 겹쳐 넣지 않는다
  {tool: 'square',        aliases: ['직각자']},
  {tool: 'saw',           aliases: ['톱', '줄톱']},
  {tool: 'pliers',        aliases: ['플라이어', '펜치', '뺀찌']},
  {tool: 'long_nose',     aliases: ['롱노즈', '롱로즈', '롱노우즈', '롱노즈플라이어', '롱노즈펜치']},
  {tool: 'scissors',      aliases: ['가위']}
] AS row
MERGE (t:Tool {name: row.tool})
SET t.kind = coalesce(row.kind, t.kind),
    t.ko = coalesce(row.ko, row.aliases[0])  // Neo4j 화면에서 한글 이름으로 볼 때 쓴다
WITH t, row
UNWIND row.aliases AS text
MERGE (a:Alias {text: text})
MERGE (a)-[:REFERS_TO]->(t);

// 소재
UNWIND [
  {material: '못',     aliases: ['못']},
  {material: '볼트',   aliases: ['볼트']},
  {material: '너트',   aliases: ['너트']},
  {material: '나사',   aliases: ['나사', '나사못', '스크류']},
  {material: '철사',   aliases: ['철사', '와이어']},
  {material: '금속',   aliases: ['금속', '철판', '알루미늄']},  // '쇠'는 쇠자, 쇠줄과 겹쳐 넣지 않는다
  {material: '종이',   aliases: ['종이', '색종이', '도화지']},
  {material: '필름',   aliases: ['필름', '비닐', '시트지', '코팅지']},
  {material: '폼보드', aliases: ['폼보드', '폼 보드', '우드락', '스티로폼', '아이소핑크']},
  {material: '골판지', aliases: ['골판지', '박스', '상자', '하드보드지', '두꺼운 종이']},
  {material: '나무',   aliases: ['나무', '목재', '합판']}
] AS row
MERGE (m:Material {name: row.material})
WITH m, row
UNWIND row.aliases AS text
MERGE (a:Alias {text: text})
MERGE (a)-[:REFERS_TO]->(m);

// 작업. 공구가 여럿이면 사용자에게 되묻는다.
// present: 작업 영역에 이 공구가 있을 때만, absent: 없을 때만 쓴다. 비우면 늘 쓴다.
// 얇은 것은 가위로 자르되 자가 있으면 자를 대고 칼로 긋는다. 두꺼운 것은 가위가 들어가지 않아 늘 칼이다.
UNWIND [
  {action: '박기',   material: '못',     tool: 'hammer'},
  {action: '자르기', material: '종이',   tool: 'cutter',   present: 'ruler'},
  {action: '자르기', material: '종이',   tool: 'scissors', absent: 'ruler'},
  {action: '자르기', material: '필름',   tool: 'cutter',   present: 'ruler'},
  {action: '자르기', material: '필름',   tool: 'scissors', absent: 'ruler'},
  {action: '자르기', material: '폼보드', tool: 'cutter'},
  {action: '자르기', material: '골판지', tool: 'cutter'},
  {action: '자르기', material: '나무',   tool: 'saw'},
  {action: '조이기', material: '나사',   tool: 'screwdriver'},
  {action: '조이기', material: '볼트',   tool: 'wrench'},        // 크기가 맞는 렌치가 없으면 몽키. 어느 것인지 되묻는다
  {action: '조이기', material: '볼트',   tool: 'monkey_wrench'},
  {action: '조이기', material: '볼트',   tool: 'monkey_wrench_blue'},
  {action: '조이기', material: '너트',   tool: 'wrench'},
  {action: '조이기', material: '너트',   tool: 'monkey_wrench'},
  {action: '조이기', material: '너트',   tool: 'monkey_wrench_blue'},
  {action: '풀기',   material: '나사',   tool: 'screwdriver'},
  {action: '풀기',   material: '볼트',   tool: 'wrench'},
  {action: '풀기',   material: '볼트',   tool: 'monkey_wrench'},
  {action: '풀기',   material: '볼트',   tool: 'monkey_wrench_blue'},
  {action: '풀기',   material: '너트',   tool: 'wrench'},
  {action: '풀기',   material: '너트',   tool: 'monkey_wrench'},
  {action: '풀기',   material: '너트',   tool: 'monkey_wrench_blue'},
  {action: '구부리기', material: '철사', tool: 'pliers'},
  {action: '다듬기', material: '금속',   tool: 'file'},
  {action: '선 긋기', material: '종이',   tool: 'ruler'},
  {action: '선 긋기', material: '폼보드', tool: 'ruler'},
  {action: '선 긋기', material: '나무',   tool: 'ruler'},
  {action: '직각 재기', material: '나무', tool: 'square'}
] AS row
MATCH (m:Material {name: row.material}), (t:Tool {name: row.tool})
MERGE (c:Action {name: row.action})
MERGE (j:Job {name: row.material + ' ' + row.action})
MERGE (j)-[:ACTION]->(c)
MERGE (j)-[:MATERIAL]->(m)
MERGE (j)-[n:NEEDS]->(t)
SET n.present = row.present, n.absent = row.absent;
