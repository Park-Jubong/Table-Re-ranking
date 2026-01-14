import pandas as pd
import jsonlines
import json
from tqdm import tqdm
import numpy as np
from time import sleep
import openai
from openai import OpenAI 

print("Reading Datasets")

# read NQ-tables dataset
table_data = "./tables/tables.jsonl"
tables = []
table_ids = []
with jsonlines.open(table_data, "r") as file :
    for line in file : 
        tables.append(line)
        table_ids.append(line["tableId"])

# {"columns": [{"text": ""}, {"text": ""}, {"text": "Born"}, {"text": "Residence"}, {"text": "Occupation"}, {"text": "Years\u00a0active"}, {"text": "Height"}, {"text": "Television"}, {"text": "Children"}], "rows": [{"cells": [{"text": "Lesley Joseph"}, {"text": "Joseph in Cardiff, Wales, May 2011"}, {"text": "Lesley Diana Joseph  14 October 1945 (age\u00a072) Finsbury Park, Haringey, London, England"}, {"text": "Hampstead, North London"}, {"text": "Broadcaster, actress"}, {"text": "1969\u2013present"}, {"text": "5\u00a0ft 2\u00a0in (1.57\u00a0m)"}, {"text": "Birds of a Feather"}, {"text": "2"}]}], "tableId": "Lesley Joseph_A1D55A57012E3362", "documentTitle": "Lesley Joseph", "documentUrl": "https://en.wikipedia.org//w/index.php?title=Lesley_Joseph&amp;oldid=843506707"}

dev_data = "./interactions/dev.jsonl"
dev = []
dev_ids = []
with jsonlines.open(dev_data, "r") as file :
    for line in file : 
        # if line['id'] in dev_ids :
        #     pass
        # else : 
        #     dev_ids.append(line['id'])
        #     dev.append(line)
        dev.append(line)

# {"id": "train_-8299677311763995761_0", "table": {"columns": [{"text": ""}, {"text": ""}, {"text": "Genre"}, {"text": "Created by"}, {"text": "Starring"}, {"text": "Narrated by"}, {"text": "Theme music composer"}, {"text": "Opening theme"}, {"text": "Composer(s)"}, {"text": "Country of origin"}, {"text": "Original language(s)"}, {"text": "No. of seasons"}, {"text": "No. of episodes"}, {"text": ""}, {"text": "Executive producer(s)"}, {"text": "Producer(s)"}, {"text": "Location(s)"}, {"text": "Camera setup"}, {"text": "Running time"}, {"text": "Production company(s)"}, {"text": "Distributor"}, {"text": ""}, {"text": "Original network"}, {"text": "Picture format"}, {"text": "Original release"}, {"text": ""}], "rows": [{"cells": [{"text": "One Tree Hill"}, {"text": "Series intertitle, seasons 1\u20134 and 8"}, {"text": "Drama"}, {"text": "Mark Schwahn"}, {"text": "Chad Michael Murray James Lafferty Hilarie Burton Bethany Joy Lenz Paul Johansson Sophia Bush Barry Corbin Craig Sheffer Moira Kelly Barbara Alyn Woods Lee Norris Antwon Tanner Danneel Harris Jackson Brundage Lisa Goldstein Austin Nichols Robert Buckley Shantel VanSanten Jana Kramer Stephen Colletti Tyler Hilton"}, {"text": "Seasons 1\u20136: Chad Michael Murray Season 7 (episodes 1\u201312): Paul Johansson Season 8: Bethany Joy Lenz"}, {"text": "Seasons 1\u20134: Gavin DeGraw Season 8: Various artists"}, {"text": "\"I Don't Want to Be\" by Gavin DeGraw"}, {"text": "John E. Nordstrom Mark Morgan Mark Snow Grace Potter Matthew Caws"}, {"text": "United States"}, {"text": "English"}, {"text": "9"}, {"text": "187 (list of episodes)"}, {"text": "Production"}, {"text": "Mark Schwahn Michael Tollin Brian Robbins Joe Davola Greg Prange Mark B. Perry"}, {"text": "Maureen Milligan David Blake Hartley Kelly R. Tenney Les Bulter David Strauss Mike Herro Karin Gist Adele Lim R. Lee Fleming Jr. Lynn Raynor John A. Norris Roger Grant"}, {"text": "Wilmington, North Carolina"}, {"text": "Single-camera setup"}, {"text": "39\u201344 minutes"}, {"text": "Mastermind Laboratories Tollin/Robbins Productions Warner Bros. Television"}, {"text": "Warner Bros. Television Distribution"}, {"text": "Release"}, {"text": "The WB (2003\u20132006) The CW (2006\u20132012)"}, {"text": "480i SDTV 1080i HDTV"}, {"text": "September 23, 2003\u00a0\u2013 April 4, 2012"}, {"text": "www.cwtv.com/shows/one-tree-hill"}]}], "tableId": "One Tree Hill (TV series)_F62C2191AF13884B", "documentTitle": "One Tree Hill (TV series)", "documentUrl": "https://en.wikipedia.org//w/index.php?title=One_Tree_Hill_(TV_series)&amp;oldid=807616631", "alternativeDocumentUrls": ["https://en.wikipedia.org//w/index.php?title=One_Tree_Hill_(TV_series)&amp;oldid=804930891"]}, "questions": [{"id": "train_-8299677311763995761_0_0", "originalText": "how many seasons are there in one tree hill", "answer": {"answerTexts": ["9"]}}]}


def ask_llm_base(prompt) :
    secret_key = 'enter_your_key'
    openai.api_key = secret_key
    openai.organization = 'enter_your_key'
    
    while True :
        try :
            # ChatGPT
            query_chat = openai.chat.completions.create(
                model = "gpt-3.5-turbo",
                messages = [
                    {"role" : "user", "content" : prompt}
                ],
                temperature=0
            )
            
            choices = query_chat.choices[0]
            reply = choices.message.content
            
            break
        
        except :
            sleep(1)

    return reply


def ask_rankgpt(prompt_type, num_k, query, hits) :
    from rankgpt.rank_gpt import create_permutation_instruction, run_llm, receive_permutation
            
    secret_key = 'enter_your_key'
    openai.api_key = secret_key
    openai.organization = 'enter_your_key'
    
    
    # # rerank without title
    # hits_wo_title = []
    # for i in hits :
    #     wo_title = i['content'].split("Content: ")[1]
    #     hits_wo_title.append({'content' : f"Content: {wo_title}"})      
    # item = {'query': query, 'hits': hits_wo_title}
   
    item = {'query': query, 'hits': hits}

    # (1) Create permutation generation instruction
    messages = create_permutation_instruction(prompt_type, item=item, rank_start=0, rank_end=num_k, model_name='gpt-3.5-turbo')
    # (2) Get ChatGPT predicted permutation
    permutation = run_llm(messages, api_key=secret_key, model_name='gpt-3.5-turbo')
    # (3) Use permutation to re-rank the passage
    item = receive_permutation(item, permutation, rank_start=0, rank_end=num_k)
    
    # # rerank without title
    # for i in hits :
    #     if i['content'].split("Content: ")[1] == item["hits"][0]['content'].split("Content: ")[1] :
    #         return i['content'].split("Content: ")[0].replace("Title: ", "")
            
    
    return item["hits"][0]['content'], item["hits"]

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
tokenizer = AutoTokenizer.from_pretrained("yale-nlp/bart-large-finetuned-qtsumm")
model = AutoModelForSeq2SeqLM.from_pretrained("yale-nlp/bart-large-finetuned-qtsumm")

def qtsumm_inference(question, table) :
    # encoded_input = tokenizer(question + " " + str(trunc_table), return_tensors='pt')
    # output = model.generate(encoded_input['input_ids'], max_length = 256)
    # summ = tokenizer.decode(output[0], skip_special_token=True)
    
    qtsumm_prompt = '''Table : 
[TABLE]

Using the information from the table, summarize a paragraph-long response to the following user query: [QUERY]'''
    qtsumm_prompt = qtsumm_prompt.replace("[TABLE]", str(table)).replace("[QUERY]", question)
    summ = ask_llm_base(qtsumm_prompt)
    # print(summ)
    return summ


totto_dataset = "../totto_data/totto_train_data.jsonl"
totto_datas = []
queries = []
with jsonlines.open(totto_dataset, "r") as file :
    for line in file : 
        totto_datas.append(line)
        queries.append(line["sentence_annotations"][0]["final_sentence"])

from sentence_transformers import SentenceTransformer, util
emb_model = SentenceTransformer("all-MiniLM-L6-v2")
train_emb = emb_model.encode(queries)
    
# read Totto dataset
def read_totto (question, totto_datas, train_emb) :

    highlight_examples = []
    description_examples = []
    
    # # random sample
    # for data in totto_datas[:1] :
    #     table_txt_ = []
    #     for i in data["table"] :
    #         temp = []
    #         for j in i :
    #             temp.append(str(j["value"]))
    #         table_txt_.append(str(temp))
    #     table_txt = "\n".join(table_txt_)
        
    # Exmaple Selection
    question_emb = emb_model.encode(question)
    sims = util.cos_sim(question_emb, train_emb)
     
    temp = {}
    for q, sim, t in zip(queries, sims[0], totto_datas) :
        temp[q] = [sim, t]
    temp = sorted(temp.items(), key=lambda item: item[1][0], reverse=True)
    data = temp[0][1][1]

    table_txt_ = []
    for i in data["table"] :
        temp = []
        for j in i :
            temp.append(str(j["value"]))
        table_txt_.append(str(temp))
    table_txt ="\n".join(table_txt_)
    if len(table_txt.split(" ")) > 2500 :
        table_txt = " ".join(table_txt.split(" ")[:2500])
    
    
    query = data["sentence_annotations"][0]["final_sentence"]
    highlighted_cells = data["highlighted_cells"]
    
    highlight_example_txt = f"{table_txt}\nQuery : {query}\nSelected Cells : {highlighted_cells}"
    # highlight_examples.append(highlight_example_txt)
    
    description_example_txt = f"{table_txt}\nSelected Cells : {highlighted_cells}\nSelected Cells based Table Summary : {query}"
    # description_examples.append(description_example_txt)
    
    # highlight_examples = str(highlight_examples)
    # description_examples = str(description_examples)
    # return highlight_examples, description_examples


    return highlight_example_txt, description_example_txt
    

def cell_selection(highlight_examples, question, table, final_content) :

    # from sentence_transformers import SentenceTransformer, util
    # model = SentenceTransformer("all-MiniLM-L6-v2")
    # question_emb = model.encode(question)
    # descs_emb = model.encode(totto_descs)
    # sims = util.cos_sim(question_emb, descs_emb)
        
    highlight_prompt = '''**Examples**
[Examples]
    
Look at the table and query below and label the Selected Cells as in the example above.
The Selected Cells should select cells that are closely related to the Query.
And the Selected Cells field is a List[[row_index, column_index]] where each [row_index, column_index] pair indicates that table[row_index][column_index] is selected.
Each row_index and column_index starts from 0 and the first cell's index is [0, 0].

[Table]
Query : [Query]
Selected Cells : '''

    highlight_prompt = highlight_prompt.replace("[Examples]", highlight_examples).replace("[Table]", table).replace("[Query]", question)

    full_table = []
    full_table.append(final_content['header'])
    for i in final_content['rows']:
        full_table.append(i)
        
    selected_cells = ask_llm_base(highlight_prompt)
    try: 
        highlighted_cells = selected_cells.split('], ')
        flattend_cells = []
        for i in highlighted_cells :
            cell = i.replace('[', '').replace(']', '')
            x = int(cell.split(', ')[0])
            y = int(cell.split(', ')[1])
            flattend_cells.append(full_table[x][y])
        return selected_cells, str(flattend_cells)
    
    except : 
        return selected_cells, "There's no Selected Cells"
     
def make_subtable (selected_cells, final_content) :
    full_table = []
    full_table.append(final_content['header'])
    for i in final_content['rows']:
        full_table.append(i)
        
    # try: 
    #     highlighted_cells = selected_cells.split('], ')
    #     flattend_cells = []
    #     for i in highlighted_cells :
    #         cell = i.replace('[', '').replace(']', '')
    #         x = int(cell.split(', ')[0])
    #         y = int(cell.split(', ')[1])
    #         flattend_cells.append({final_content["header"][y] : full_table[x][y]})
    #     return str(flattend_cells)
    
    # except : 
    #     return "There's no Selected Cells"
    
    ys = []
    xs = [0]
    try : 
        highlighted_cells = selected_cells.split('], ')
        flattend_cells = []
        for i in highlighted_cells :
            cell = i.replace('[', '').replace(']', '')
            x = int(cell.split(', ')[0])
            y = int(cell.split(', ')[1])
            xs.append(x)
            ys.append(y)
        
        xs = list(set(xs))
        ys = list(set(ys))
        
        for x in xs : 
            temp = []
            for y in ys :
                temp.append(full_table[x][y])
            flattend_cells.append(temp)
                
        return str(flattend_cells)
    except : 
        return "There's no Selected Cells"
    
    
# def table_description(totto_data, totto_descs, dev_data, question, table) :
def table_description(description_examples, query, table, final_content, selected_cells, flattened_cells) :

    # from sentence_transformers import SentenceTransformer, util
    # model = SentenceTransformer("all-MiniLM-L6-v2")
    # question_emb = model.encode(question)
    # descs_emb = model.encode(totto_descs)
    # sims = util.cos_sim(question_emb, descs_emb)
    
    description_prompt = '''**Examples**
[Examples]

Look at the Table and Selected Cells below and label the Selected Cells based Table Summary as in the example above.
Selected Cells refers to the index of the cells selected in the table.
Generate a Selected Cells based Table Summary that explain them well.

[Table]
Selected Cells : [Highlighted_cells]
Selected Cells based Table Summary : '''
    description_prompt = description_prompt.replace("[Examples]", description_examples).replace("[Table]", table).replace("[Highlighted_cells]", selected_cells)
    description = ask_llm_base(description_prompt)

    return description



def main() :
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--rerank_method', type=str, default = "",
                        help="choose prompt type")

    args = parser.parse_args()
    
    dtr_file = "../tapas/models/nq/dev_knn.jsonl"
    dtr_data = []
    with jsonlines.open(dtr_file, "r") as file :
        for line in file : 
            dtr_data.append(line)
            

    num_k = 10
    save_data = []
    print("Start Re-ranking")
    
    selected_cells_data = []
    flattened_cells_data = []
    desc_data = []
    
    additional_ = "./results/results_full/additional_info.json"
    with open(additional_, 'r') as file : 
        additional_info = json.load(file)
    
    for i, d in enumerate(tqdm(dev[:])) : 
        query = d["questions"][0]["originalText"]
        
        highlight_examples, description_examples = read_totto(query, totto_datas, train_emb)

        ideal_top_k = []
        desc_ideal_top_k = []
        summ_ideal_top_k = []
        flat_cell_ideal_top_k = []
        
        selected_cells_temp = []
        flattened_cells_temp = []
        desc_temp = []
            
        
        # gt_table_idx = table_ids.index(d["table"]["tableId"])
        # for j in range(0, num_k) : 
        #     cand_title = tables[gt_table_idx-j]["tableId"]
            
        #     header = []
        #     for k in tables[gt_table_idx-j]["columns"] :
        #         header.append(str(k["text"]))
        #     header_txt = str(header)
            
        #     content = []
        #     content_txt = []
        #     for k in tables[gt_table_idx-j]["rows"] :
        #         temp = []
        #         for l in k["cells"] : 
        #             temp.append(str(l["text"]))
                
        #         content.append(temp)
        #         content_txt.append(str(temp))

        for j in dtr_data :
            if j['query_id'] == d['id'] + "_0":
                top_k_data = j["table_scores"][:num_k]
                break
            else : 
                pass


        for idx, j in enumerate(top_k_data) :            
            cand_idx = table_ids.index(j["table_id"])
            cand_title = tables[cand_idx]["tableId"]
            header = []
            for k in tables[cand_idx]["columns"] :
                if len(tokenizer.encode(str(k["text"]))) > 300 :
                    header.append(tokenizer.decode(tokenizer.encode(str(k["text"]))[:300]))
                else :    
                    header.append(str(k["text"]))
            header_txt = str(header)
            
            total_tok_len = len(tokenizer.encode(header_txt))
            
            content = []
            content_txt = []
            for k in tables[cand_idx]["rows"] :
                temp = []
                for l in k["cells"] : 
                    if len(tokenizer.encode(str(l["text"]))) > 500 :
                        temp.append(tokenizer.decode(tokenizer.encode(str(l["text"]))[:500]))
                    else :    
                        temp.append(str(l["text"]))

                    # temp.append(str(l["text"]))
                content.append(temp)
                content_txt.append(str(temp))
                
                total_tok_len = total_tok_len + len(tokenizer.encode(str(temp)))
                    
                if total_tok_len > 2500 :
                    content.append(["· · ·"])
                    break

             
            cand_content_txt = header_txt + "\n"+"\n".join(content_txt)
            final_content = {"header" : header, "rows" : content}

    
            if args.rerank_method == "flatten" :
                ideal_top_k.append({'content' : f"Title: {cand_title} Flattened_Table: {str(final_content)}"}) 
                
            elif args.rerank_method == "qtsumm_wt" :
                summ = qtsumm_inference(query, final_content)
                summ_ideal_top_k.append({'content' : f"Title: {cand_title} Summary: {summ} Flattened_Table: {str(final_content)}" })
            elif args.rerank_method == "qtsumm_wot" :
                summ = qtsumm_inference(query, final_content)
                summ_ideal_top_k.append({'content' : f"Title: {cand_title} Summary: {summ}"})
                
            elif args.rerank_method == "cell_flatten_wt" :
                # selected_cells, flattened_cells = cell_selection(highlight_examples, query, cand_content_txt, final_content)
                # flat_cell_ideal_top_k.append({'content' : f"Title: {cand_title} Query-related_Selected_Cells: {flattened_cells} Flattened_Table: {str(final_content)}"})
                selected_cells = additional_info["selected_cells"][i][idx]
                flattened_cells = make_subtable(selected_cells, final_content)
                flat_cell_ideal_top_k.append({'content' : f"Title: {cand_title} Query-related_Selected_Cells: {flattened_cells} Flattened_Table: {str(final_content)}"})
            elif args.rerank_method == "cell_flatten_wot" :
                # selected_cells, flattened_cells = cell_selection(highlight_examples, query, cand_content_txt, final_content)
                selected_cells = additional_info["selected_cells"][i][idx]
                flattened_cells = make_subtable(selected_cells, final_content)
                flat_cell_ideal_top_k.append({'content' : f"Title: {cand_title} Query-related_Selected_Cells: {flattened_cells}"})

            elif args.rerank_method == "desc_method_wt" : 
                selected_cells, flattened_cells = cell_selection(highlight_examples, query, cand_content_txt, final_content)
                desc = table_description(description_examples, query, cand_content_txt, final_content, selected_cells, flattened_cells)
                desc_ideal_top_k.append({'content' : f"Title: {cand_title} Selected_Cells_based_Table_Summary: {desc} Flattened_Table: {str(final_content)}"})
                
                selected_cells_temp.append(selected_cells)
                flattened_cells_temp.append(flattened_cells)
                desc_temp.append(desc)
                
            elif args.rerank_method == "desc_method_wot" : 
                # selected_cells, flattened_cells = cell_selection(highlight_examples, query, cand_content_txt, final_content)
                # desc = table_description(description_examples, query, cand_content_txt, final_content, selected_cells, flattened_cells)
                # desc_ideal_top_k.append({'content' : f"Title: {cand_title} Selected_Cells_based_Table_Summary: {desc}"})
                selected_cells = additional_info["selected_cells"][i][idx]
                flattened_cells = additional_info["flattened_cells"][i][idx]
                desc = additional_info["desc"][i][idx]
                desc_ideal_top_k.append({'content' : f"Title: {cand_title} Selected_Cells_based_Table_Summary: {desc}"})
            
            elif args.rerank_method == "none" :
                flat_cell_ideal_top_k.append({'content' : f"Title: {cand_title} Content: {str(final_content)}"})
            
                
        # re-ranking
        if args.rerank_method == "flatten" :
            top_1, rerank_result = ask_rankgpt(args.rerank_method, num_k, query, ideal_top_k)
            top_1 = top_1.split("Flattened_Table: ")[0].replace("Title: ", "")
            
        elif "qtsumm" in args.rerank_method :
            top_1, rerank_result = ask_rankgpt(args.rerank_method, num_k, query, summ_ideal_top_k)
            top_1 = top_1.split("Summary: ")[0].replace("Title: ", "")

        elif "cell_flatten" in args.rerank_method :
            top_1, rerank_result = ask_rankgpt(args.rerank_method, num_k, query, flat_cell_ideal_top_k)
            top_1 = top_1.split("Query-related_Selected_Cells: ")[0].replace("Title: ", "")
        
        elif "desc_method" in args.rerank_method :
            top_1, rerank_result = ask_rankgpt(args.rerank_method, num_k, query, desc_ideal_top_k)
            top_1 = top_1.split("Selected_Cells_based_Table_Summary: ")[0].replace("Title: ", "")
            
            # selected_cells_data.append(selected_cells_temp)
            # flattened_cells_data.append(flattened_cells_temp)
            # desc_data.append(desc_temp)
            
            # with open(f"./results/results_full/additional_info.json", 'wt') as out:
            #     json.dump({"selected_cells" : selected_cells_data, "flattened_cells": flattened_cells_data, "desc" : desc_data}, out, sort_keys=False, indent=2, separators=(',', ': '))
                
        elif args.rerank_method == "none" :
            top_1 = dtr_data[i]["table_scores"][0]["table_id"]
            rerank_result = flat_cell_ideal_top_k


        if top_1.strip() == d["table"]["tableId"].strip() : 
            correct = 1
        else :
            correct = 0
            
            
        save_data.append({"id": d["id"], "query" : query, "answer_table" : d["table"]["tableId"].strip(), "prediction" : top_1.strip(), "correct" : correct, "input" : rerank_result})    
        # save_data.append({"id": d["id"], "query" : query, "answer_table" : d["table"]["tableId"].strip(), "prediction" : top_1.strip(), "correct" : correct, "input" : rerank_result})
        with open(f"./results/results_full/{args.rerank_method}.json", 'wt') as out:
            json.dump(save_data, out, sort_keys=False, indent=2, separators=(',', ': ')) 
        
        
        
        total = 0
        for i in save_data :
            total = total + i["correct"]
        if len(save_data) % 50 == 0 :
            print(f"total : {total}, R@1 : {total / len(save_data)}")
        
if __name__ == '__main__':
    main()
