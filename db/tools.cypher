// 공구, 소재, 작업과 별명. 내용을 추가할 때 이 파일을 고치고 다시 실행한다.
// 여러 번 실행해도 중복되지 않는다. 여기서 지운 줄은 DB에서 따로 지워야 한다.
//
// 실행 (저장소 루트에서):
//   set -a; source .env; set +a
//   docker exec -i -e NEO4J_USERNAME=neo4j -e NEO4J_PASSWORD gadgetool-neo4j cypher-shell < db/tools.cypher

CREATE CONSTRAINT tool_name IF NOT EXISTS FOR (t:Tool) REQUIRE t.name IS UNIQUE;
CREATE CONSTRAINT group_name IF NOT EXISTS FOR (g:Group) REQUIRE g.name IS UNIQUE;
CREATE CONSTRAINT alias_text IF NOT EXISTS FOR (a:Alias) REQUIRE a.text IS UNIQUE;
CREATE CONSTRAINT material_name IF NOT EXISTS FOR (m:Material) REQUIRE m.name IS UNIQUE;
CREATE CONSTRAINT action_name IF NOT EXISTS FOR (c:Action) REQUIRE c.name IS UNIQUE;
CREATE CONSTRAINT job_name IF NOT EXISTS FOR (j:Job) REQUIRE j.name IS UNIQUE;

// 공구 분류(Group)와 종류(Tool)
// - Group은 YOLO가 알아보는 이름(webcam_s14, tools12_s17 모델)이다. nut_plate, bolt는 소재라 넣지 않는다.
// - Tool은 실제 물건 하나다. 걸이판 자리, 치수(tools.json), 코드는 모두 Tool 이름을 쓴다.
//   종류가 하나뿐이면 공구와 이름이 같다(hammer → hammer).
// - 같은 Group의 Tool은 같은 일을 한다. 작업(Job)은 Group으로 적고, 넣을 때 그 안의 Tool마다 NEEDS를 만든다.
// - group_aliases는 그 안의 모든 Tool을 가리킨다("몽키" → 두 몽키). 그래서 말하면 어느 것인지 되묻는다.
// 새 종류를 등록하면 (t)-[:IS_A]->(g)를 만들고 같은 Group의 NEEDS를 따라 만든다.
UNWIND [
  {group: 'hammer',        ko: '망치',       tools: [{tool: 'hammer',        aliases: ['망치', '해머', '장도리', '망취']}]},
  {group: 'cutter',        ko: '커터칼',     tools: [{tool: 'cutter',        aliases: ['커터칼', '커터', '칼']}]},
  {group: 'ruler',         ko: '쇠자',       tools: [{tool: 'ruler',         aliases: ['쇠자']}]},  // '자'는 짧아서 잘못 인식하기 쉬워 넣지 않는다
  {group: 'screwdriver',   ko: '드라이버',   tools: [{tool: 'screwdriver',   aliases: ['드라이버', '도라이바']}]},
  {group: 'monkey_wrench', ko: '몽키스패너', group_aliases: ['몽키', '몽키렌치', '몽키스패너', '멍키', '몽끼'], tools: [
    {tool: 'monkey_wrench',      ko: '검은 몽키', aliases: ['검은몽키']},
    {tool: 'monkey_wrench_blue', ko: '파란 몽키', aliases: ['파란몽키', '파란색몽키']}]},
  {group: 'wrench',        ko: '렌치',       tools: [{tool: 'wrench',        aliases: ['렌치', '스패너', '렌찌']}]},
  {group: 'file',          ko: '쇠줄',       tools: [{tool: 'file',          aliases: ['쇠줄']}]},  // '줄'은 "망치 줄래"와 겹쳐 넣지 않는다
  {group: 'square',        ko: '직각자',     tools: [{tool: 'square',        aliases: ['직각자']}]},
  {group: 'saw',           ko: '톱',         tools: [{tool: 'saw',           aliases: ['톱', '줄톱']}]},
  {group: 'pliers',        ko: '플라이어',   tools: [
    {tool: 'pliers',             aliases: ['플라이어', '펜치', '뺀찌']},   // 종류를 모르는 플라이어. YOLO와 화면이 이 이름을 쓴다
    {tool: 'long_nose',          aliases: ['롱노즈', '롱로즈', '롱노우즈', '롱노즈플라이어', '롱노즈펜치']}]}
] AS row
MERGE (g:Group {name: row.group})
SET g.ko = row.ko
WITH g, row
UNWIND row.tools AS item
MERGE (t:Tool {name: item.tool})
SET t.kind = row.group,
    t.ko = coalesce(item.ko, item.aliases[0])  // Neo4j 화면에서 한글 이름으로 볼 때 쓴다
MERGE (t)-[:IS_A]->(g)
WITH t, row, item
UNWIND coalesce(row.group_aliases, []) + item.aliases AS text
MERGE (a:Alias {text: text})
MERGE (a)-[:REFERS_TO]->(t);

// 빠진 공구. 예전 DB에 남아 있으면 지운다. 가위는 YOLO에 없다
MATCH (t:Tool) WHERE t.name IN ['scissors'] DETACH DELETE t;
MATCH (a:Alias) WHERE NOT (a)-[:REFERS_TO]->() DELETE a;

// 소재
UNWIND [
  {material: '못',     aliases: ['못']},
  {material: '볼트',   aliases: ['볼트']},
  {material: '너트',   aliases: ['너트']},
  {material: '너트 플레이트', aliases: ['너트 플레이트', '너트판', '플레이트']},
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

// 작업. 공구 분류(group)로 적는다. 그 분류의 종류가 여럿이면 사용자에게 되묻는다.
// present: 작업 영역에 이 공구가 있을 때만, absent: 없을 때만 쓴다. 비우면 늘 쓴다.
// 자가 있으면 자를 대고 칼로 긋는다. 두꺼운 것은 늘 칼이다.
UNWIND [
  {action: '박기',   material: '못',     group: 'hammer'},
  {action: '자르기', material: '종이',   group: 'cutter',   present: 'ruler'},
  {action: '자르기', material: '필름',   group: 'cutter',   present: 'ruler'},
  {action: '자르기', material: '폼보드', group: 'cutter'},
  {action: '자르기', material: '골판지', group: 'cutter'},
  {action: '자르기', material: '나무',   group: 'saw'},
  {action: '조이기', material: '나사',   group: 'screwdriver'},
  {action: '조이기', material: '볼트',   group: 'wrench'},        // 크기가 맞는 렌치가 없으면 몽키. 어느 것인지 되묻는다
  {action: '조이기', material: '볼트',   group: 'monkey_wrench'},
  {action: '조이기', material: '볼트',   group: 'screwdriver'},
  {action: '조이기', material: '너트',   group: 'wrench'},
  {action: '조이기', material: '너트',   group: 'monkey_wrench'},
  {action: '조이기', material: '너트',   group: 'screwdriver'},
  {action: '풀기',   material: '나사',   group: 'screwdriver'},
  {action: '풀기',   material: '볼트',   group: 'wrench'},
  {action: '풀기',   material: '볼트',   group: 'monkey_wrench'},
  {action: '풀기',   material: '볼트',   group: 'screwdriver'},
  {action: '풀기',   material: '너트',   group: 'wrench'},
  {action: '풀기',   material: '너트',   group: 'monkey_wrench'},
  {action: '풀기',   material: '너트',   group: 'screwdriver'},
  {action: '고정하기', material: '볼트',          group: 'screwdriver'},
  {action: '고정하기', material: '너트 플레이트', group: 'screwdriver'},
  {action: '구부리기', material: '철사', group: 'pliers'},
  {action: '다듬기', material: '금속',   group: 'file'},
  {action: '선 긋기', material: '종이',   group: 'ruler'},
  {action: '선 긋기', material: '폼보드', group: 'ruler'},
  {action: '선 긋기', material: '나무',   group: 'ruler'},
  {action: '직각 재기', material: '나무', group: 'square'}
] AS row
MATCH (m:Material {name: row.material}), (:Group {name: row.group})<-[:IS_A]-(t:Tool)
MERGE (c:Action {name: row.action})
MERGE (j:Job {name: row.material + ' ' + row.action})
MERGE (j)-[:ACTION]->(c)
MERGE (j)-[:MATERIAL]->(m)
MERGE (j)-[n:NEEDS]->(t)
SET n.present = row.present, n.absent = row.absent;
