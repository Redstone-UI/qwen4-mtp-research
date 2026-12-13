"""Frozen bilingual workload. Single-turn, no tools, one answer, 256 tokens at most."""
import hashlib
import json
import re
import sqlite3
from pathlib import Path

TARGET = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
LIMIT = 256
ROOT = Path(__file__).resolve().parent / "results" / "tasks-v1"
ROOT.mkdir(exist_ok=True)
CASES = []


def task(group, prompt, answer):
    CASES.append(dict(id=f"{len(CASES)+1:02}", group=group,
                      prompt=prompt, expected=answer))


def js(group,prompt,answer):
    task(group,prompt+"\nReturn only valid JSON. No Markdown or explanation.",answer)


js("extract","提取最终已确认的发货计划，字段为订单号id、整数件数qty、日期date(YYYY-MM-DD)、目的地city。记录：2026年5月，A07原定21日发南京12件。更正：改发无锡，减少2件，延期两天。物流已确认。后续有人建议再多发4件，未获批。",{"id":"A07","qty":10,"date":"2026-05-23","city":"无锡"})
js("extract","From this issue log return the IDs of tickets still open in order of their FIRST opening, as a JSON string array. + opens or reopens, - closes: +T4 +T9 -T4 +T3 +T4 -T9 +T7 -T3 +T9.",["T4","T9","T7"])
js("extract","会议记录：小白希望下周发布。小方承诺周三前补齐测试；周三改为周五。小刘接手补齐测试，小方转为审核，审核日期未定。仅输出两项确定任务（补齐测试、审核），按此顺序，每项字段 owner、task、due，缺失用null，日期用周几。",[{"owner":"小刘","task":"补齐测试","due":"周五"},{"owner":"小方","task":"审核","due":None}])
js("extract","Extract the final USD prices per item as an object keyed by SKU. A-3 is $25, B-8 is $30, C-1 is $20. A-3 revised to $27; remove discontinued B-8. 'C-1 to $19' was rejected. No tax.",{"A-3":27,"C-1":20})
js("extract","从日志中按出现顺序取出唯一 IPv4 地址字符串，忽略端口、越界段和 IPv6。src=10.0.0.2:44 dst=10.0.0.8 src=10.0.0.2 bad=10.0.0.333 dst=::1 peer=192.168.1.4:8。输出字符串数组。",["10.0.0.2","10.0.0.8","192.168.1.4"])
js("extract","We logged two measurements for plot 0004: pH 6.1 then 6.4. Plot 0017: unreadable. Plot 0400: 6.3. Map plot IDs (preserve zeros) to latest pH; use null for unreadable.",{"0004":6.4,"0017":None,"0400":6.3})
js("extract","给出目录中文件扩展名频次，扩展名小写不带点。忽略无扩展名文件和以点开头的文件，复合后缀只看最后一个点。文件：a.PDF、b.pdf、c.TAR.GZ、d.gz、.gitignore、notes、.cache.json、i.JpG。输出对象。",{"pdf":2,"gz":2,"jpg":1})
js("extract","Return an object mapping reviewer to the sorted array of PR numbers still awaiting their review. #14 asks Jim and Jo. #11 asks Jo. #19 asks Jim. Jo approves #14. Jim requests changes on #19 (counts as reviewed). #20 asks Jo.",{"Jim":[14],"Jo":[11,20]})

js("transform","Merge rows by account, add signed changes, exclude zero totals. Sort by descending total then ascending account. Return arrays [account,total]. B:+4,A:+8,C:-9,B:+4,C:+9,D:-1,A:-1,A:+1.",[["A",8],["B",8],["D",-1]])
js("transform","将CSV转成对象数组，保留id为字符串，数值为整数，空值用null。CSV如下：\nid,title,n\n07,\"a,b\",2\n12,\"she said \"\"ok\"\"\",\n",[{"id":"07","title":"a,b","n":2},{"id":"12","title":'she said "ok"',"n":None}])
js("transform","Normalize paths lexically from /data/teams. Resolve each independently, handling . and ..; return null for any path that would leave /data. Array in input order: docs/../a.txt ; ../assets/x ; ../../tmp ; ./b/./c . Final period is punctuation.",["/data/teams/a.txt","/data/assets/x",None,"/data/teams/b/c"])
js("transform","合并重叠或首尾相接的半开区间并按起点升序输出二维数组。[[9,11],[1,4],[15,17],[3,6],[11,14],[7,8],[8,10],[6,7]]",[[1,14],[15,17]])
js("transform","Resolve the following fallback values. Override beats environment beats default. Only null or absence means missing; false, 0 and empty string are real values. defaults={\"k\":4,\"name\":\"dev\",\"trace\":true,\"p\":9}; env={\"k\":0,\"trace\":false,\"p\":5}; override={\"k\":null,\"name\":\"\",\"p\":null}. Output the resolved object.",{"k":0,"name":"","trace":False,"p":5})
js("transform","把设备的累计读数按时序转为相邻增量，下降表示计数器重置为0后又累积；首次读数无增量。序列 102,107,107,3,18,1,20。输出整数数组。",[5,0,3,15,1,19])
js("transform","Given a list of (id,version,status), keep the highest integer version per id and return an alphabetically sorted array of ids whose retained status is live: x/2/live, t/10/gone, t/9/live, y/1/gone, z/2/live, x/4/gone, y/3/live.",["y","z"])
js("transform","统一时间为 UTC 的 YYYY-MM-DDTHH:mmZ 格式，按输入顺序输出字符串数组。2026-01-01 03:30 +08:00；2026-02-28 22:50 -03:30；2026-06-02 00:00 +00:00。",["2025-12-31T19:30Z","2026-03-01T02:20Z","2026-06-02T00:00Z"])

js("calculation","甲组12台、乙组15台、丙组6台设备，各计划运行8小时。乙组中3台提前2小时停机，丙组另有2台仅运行3小时。计算实际总机时，输出一个整数。",248)
js("calculation","Invoice: 18 blue units at $4.50 and 7 red units at $12.00. Discount blue merchandise by 10%, then add $9.20 flat shipping, no tax. Output a single integer in cents.",16610)
js("calculation","某服务按月计费，前1000次免费，第1001至5000次每次2分，超过5000次的部分每次1分。两个月分别调用5400次和1800次。输出两个月合计费用，整数，单位分。",10000)
js("calculation","Three workers process 12, 15, and 9 jobs per hour. The first works 2 hours then leaves. The other two work from the start until a total of 132 jobs are finished. Constant rates, jobs divisible. Return total elapsed minutes as a number.",270)
js("calculation","库存80件，下单占用22件，取消其中5件，后将余下订单全部发出。新增入库11件，又收到退回的3件，其中1件报废不入库。输出当前可用库存整数。",76)
js("calculation","A batch has 2400 items. Inspection flags 5%. Of flagged items, 25% pass retest. Out of the initially unflagged items, another 14 are discarded. Output an object with integers accepted and discarded.",{"accepted":2296,"discarded":104})
js("calculation","每个文件有128 MiB，有37个文件。每个归档卷最多容纳600 MiB，单文件不可拆分，无额外开销。按顺序尽量装满，输出对象，字段 volumes 为总卷数，lastMiB 为末卷实际MiB。",{"volumes":10,"lastMiB":128})
js("calculation","Report the median and 90th percentile of these durations as {median,p90}. Use the average of middle two for median if needed and nearest rank (ceil of p*n) for p90. 10,2,7,2,25,11,3,13,9,5.",{"median":8,"p90":13})

js("workflow","09:00起，A时长35分钟，B时长50分钟，两者可并行。C依赖A，耗25分钟。D依赖B和C，耗20分钟。资源无限，无额外等待。输出每项最早完成时刻，键为A至D，值HH:mm。",{"A":"09:35","B":"09:50","C":"10:00","D":"10:20"})
js("workflow","Find earliest 30-minute slot for all within 09:00-12:00. Busy intervals are half open. Ana 09:10-09:45 and 10:45-11:30, Bo 09:00-09:20 and 10:00-10:15, Cy 11:00-11:45. Return [start,end] as HH:mm strings.",["10:15","10:45"])
js("workflow","按规则将工单分组：涉及数据丢失为P0；否则影响至少100人或无法登录为P1；其余P2。工单：A 影响12人无法登录；B 影响100人界面延迟；C 1人数据丢失；D 90人页面错位；E 300人数据丢失。以P0、P1、P2为键，每组为按输入顺序排列的ID数组。",{"P0":["C","E"],"P1":["A","B"],"P2":["D"]})
js("workflow","Return a deployment order of ALL jobs as a string array. Pick the lexicographically smallest ready job at each step. Dependencies: a requires d; b requires c; e requires a,b; f requires c; d and c have no prerequisites.",["c","b","d","a","e","f"])
js("workflow","仓库拣货按先进先出，现有批次A 8件、B 5件、C 12件，从旧到新。订单需要16件。使用工具pick，参数lines为包含batch、qty的对象数组。只输出 {\"tool\":\"pick\",\"args\":{\"lines\":[...]}}。",{"tool":"pick","args":{"lines":[{"batch":"A","qty":8},{"batch":"B","qty":5},{"batch":"C","qty":3}]}})
js("workflow","Choose the cheapest feasible vendor. Need 230 items by day 4. Vendor A: packs of 25 at $17, delivery day 5. B: packs of 40 at $29, day 3. C: packs of 30 at $21, day 4. Buy only whole packs, no fees. Return {vendor,packs,cost} with vendor letter and integer packs and total dollars.",{"vendor":"C","packs":8,"cost":168})
js("workflow","回复工单必须调用一个工具：资料不足用 ask(fields)，足够用 book(date,room,people)。必填日期、会议室和人数。用户：明天上午开会，定B3。今天2026-04-09。只输出 {\"tool\":工具名,\"args\":参数对象}，fields为缺失字段的英文参数名数组。",{"tool":"ask","args":{"fields":["people"]}})
js("workflow","Run retries after delays of 2,4,8,16 minutes after the preceding failure. Start 23:52, each failed attempt takes 1 minute. Fourth attempt succeeds. Return a JSON array of all attempt START times HH:mm including the first.",["23:52","23:55","00:00","00:09"])


def sql(prompt,reference):
    task("sql", "SQLite schema: sales(id INTEGER PRIMARY KEY, team TEXT, day INTEGER, amount INTEGER, state TEXT). "
         "State is 'paid' or 'void'. No NULL values.\n"+prompt+
         "\nReturn only a single SQLite SELECT query without Markdown.",reference)


sql("List team and sum of paid amount, only teams with at least 2 paid rows, sorted by total descending then team ascending.",
    "SELECT team,sum(amount) FROM sales WHERE state='paid' GROUP BY team HAVING count(*)>=2 ORDER BY 2 DESC,1")
sql("每组只保留日期day最新的记录，若同一天有多条，取id最大的。输出team、id、amount三列，按team升序。",
    "SELECT team,id,amount FROM sales s WHERE id=(SELECT id FROM sales WHERE team=s.team ORDER BY day DESC,id DESC LIMIT 1) ORDER BY team")
sql("List id of paid sales where amount exceeds the mean of ALL paid sales for the same team; order by id ascending.",
    "SELECT id FROM sales s WHERE state='paid' AND amount>(SELECT avg(amount) FROM sales WHERE team=s.team AND state='paid') ORDER BY id")
sql("按day升序，输出day、当天记录数、当天void记录数。没有void记录时该列为0。只显示表内有记录的日期。",
    "SELECT day,count(*),sum(state='void') FROM sales GROUP BY day ORDER BY day")
sql("Return team for every team with no paid records, alphabetically ascending. Each team once.",
    "SELECT team FROM sales GROUP BY team HAVING sum(state='paid')=0 ORDER BY team")
sql("输出每笔已付订单的id和本团队已付金额的累计和，按day升序、同日id升序累加，最终结果按id升序排列。",
    "SELECT id,sum(amount) OVER(PARTITION BY team ORDER BY day,id) FROM sales WHERE state='paid' ORDER BY id")
sql("Return the second largest distinct amount among paid sales as a single row with one column. Return a single NULL when absent.",
    "SELECT max(amount) FROM sales WHERE state='paid' AND amount<(SELECT max(amount) FROM sales WHERE state='paid')")
sql("按团队升序列出team、最早paid的day和最晚paid的day，只包含至少两个不同付费日期的团队。",
    "SELECT team,min(day),max(day) FROM sales WHERE state='paid' GROUP BY team HAVING min(day)<max(day) ORDER BY team")


def sqlcheck(text,reference):
    if not re.match(r"(?i)^(select|with)\b",text) or len(text)>3000:
        return False
    for seed in [3,9,21]:
        db = sqlite3.connect(":memory:")
        try:
            db.execute("CREATE TABLE sales(id INTEGER PRIMARY KEY, team TEXT, day INTEGER, amount INTEGER, state TEXT)")
            records = [(i, "abcd"[(i*seed+i//3)%4], (seed*i+i//2)%7,
                        11 if seed==21 else (i*seed+i//5)%11,
                        "void" if i%5==0 or (i*seed+i//3)%4==3 else "paid")
                       for i in range(1,seed+21)]
            db.executemany("INSERT INTO sales VALUES (?,?,?,?,?)",records)
            expected = db.execute(reference).fetchall()
            db.execute("PRAGMA query_only=ON")
            db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH,65536)
            db.setlimit(sqlite3.SQLITE_LIMIT_COMPOUND_SELECT,5)
            allowed = {"avg","sum","min","max","row_number","count","rank","dense_rank",
                       "coalesce","ifnull","nullif","iif","total","abs","cast","first_value","last_value"}
            def authorize(action,table,col,*unused):
                valid = action==sqlite3.SQLITE_SELECT or (action==sqlite3.SQLITE_READ and table=="sales") or (
                    action==sqlite3.SQLITE_FUNCTION and (col or "").lower() in allowed)
                return sqlite3.SQLITE_OK if valid else sqlite3.SQLITE_DENY
            db.set_authorizer(authorize)
            db.set_progress_handler(lambda:1,200000)
            if db.execute(text).fetchmany(100)!=expected:
                return False
        finally:
            db.close()
    return True


def grade(case,text):
    try:
        if case["group"]=="sql":
            return sqlcheck(text.strip(),case["expected"])
        def strict(pairs):
            if len(dict(pairs))!=len(pairs):
                raise ValueError("duplicate keys")
            return dict(pairs)
        answer=json.loads(text,object_pairs_hook=strict)
        return json.dumps(answer,sort_keys=True)==json.dumps(case["expected"],sort_keys=True)
    except (ValueError,sqlite3.Error,OverflowError,RecursionError):
        return False


def freeze():
    assert len(CASES)==40
    for case in CASES:
        text = case["expected"] if case["group"]=="sql" else json.dumps(case["expected"])
        assert grade(case,text) and not grade(case,"SELECT 1") and not grade(case,"{}"), case["id"]
    data=dict(cases=CASES,target=TARGET,limit=LIMIT,temperature=0,reasoning=False,attempts=1,
              margin_pp=5,grade_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    dest=ROOT/"manifest.json"
    if dest.exists():
        assert data==json.loads(dest.read_bytes())
    else:
        dest.write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding="utf8")
    return hashlib.sha256(dest.read_bytes()).hexdigest()


if __name__=="__main__":
    print(len(CASES),freeze())
