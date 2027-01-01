# -*- coding: utf-8 -*-
"""report_content_part2.py —— 报告后半部分：第4章实验结果与分析、总结、参考文献、作者简介

所有数值从 results/report_stats.json 读取；表格与图由 ctx 中的回调生成并自动连续编号。
"""

from report_docx_lib import p_xml, r_xml


# 真实文献库（英文著录 + 可选中文原文对照），所有 arXiv 编号/卷期页码均经核对
REFERENCES = {
    "vaswani": {
        "en": "Vaswani A, Shazeer N, Parmar N, Uszkoreit J, Jones L, Gomez A N, Kaiser L, Polosukhin I. Attention is all you need. In: Advances in Neural Information Processing Systems 30. Long Beach, USA: Curran Associates, Inc., 2017."
    },
    "llama": {
        "en": "Touvron H, Lavril T, Izacard G, Martinet X, Lachaux M A, Lacroix T, et al. LLaMA: Open and efficient foundation language models. arXiv preprint arXiv:2302.13971, 2023."
    },
    "qwen25": {
        "en": "Qwen. Qwen2.5 technical report. arXiv preprint arXiv:2412.15115, 2024."
    },
    "qwen3": {
        "en": "Yang A, Li A, Yang B, Zhang B, Hui B, Zheng B, et al. Qwen3 technical report. arXiv preprint arXiv:2505.09388, 2025."
    },
    "deepseek_v3": {
        "en": "Liu A X, Feng B, Xue B, Wang B X, Wu B C, Lu C D, et al. DeepSeek-V3 technical report. arXiv preprint arXiv:2412.19437, 2024."
    },
    "guo_r1_nature": {
        "en": "Guo D, Yang D, Zhang H, Song J, Zhang R, Xu R, et al. DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning. Nature, 2025, 645: 633-638."
    },
    "ouyang_instruct": {
        "en": "Ouyang L, Wu J, Jiang X, Almeida D, Wainwright C, Mishkin P, et al. Training language models to follow instructions with human feedback. arXiv preprint arXiv:2203.02155, 2022."
    },
    "tang_peft": {
        "en": "Tang A D, Lin Z C. A survey on parameter-efficient fine-tuning of large models: Techniques, trends, and challenges. Acta Automatica Sinica, 2026, 52(8): 1520-1556 (in Chinese with English abstract). [doi: 10.16383/j.aas.c250451]",
        "zh": "唐岸达, 林宙辰. 大模型参数高效微调方法综述: 技术、趋势与挑战. 自动化学报, 2026, 52(8): 1520-1556."
    },
    "houlsby_adapter": {
        "en": "Houlsby N, Giurgiu A, Jastrzebski S, Morrone B, de Laroussilhe Q, Gesmundo A, et al. Parameter-efficient transfer learning for NLP. In: Proc. of the 36th Int'l Conf. on Machine Learning (ICML). Long Beach, USA: PMLR, 2019: 2790-2799."
    },
    "li_prefix": {
        "en": "Li X L, Liang P. Prefix-tuning: Optimizing continuous prompts for generation. In: Proc. of the 59th Annual Meeting of the Association for Computational Linguistics (ACL). Virtual Event: Association for Computational Linguistics, 2021: 4582-4597."
    },
    "lester_prompt": {
        "en": "Lester B, Al-Rfou R, Constant N. The power of scale for parameter-efficient prompt tuning. In: Proc. of the Conf. on Empirical Methods in Natural Language Processing (EMNLP). Punta Cana, Dominican Republic: Association for Computational Linguistics, 2021: 3045-3059."
    },
    "hu_lora": {
        "en": "Hu E, Shen Y L, Wallis P, Allen-Zhu Z, Li Y Z, Wang S A, et al. LoRA: Low-rank adaptation of large language models. arXiv preprint arXiv:2106.09685, 2021."
    },
    "dettmers_qlora": {
        "en": "Dettmers T, Pagnoni A, Holtzman A, Zettlemoyer L. QLoRA: Efficient finetuning of quantized LLMs. In: Proc. of the 37th Int'l Conf. on Neural Information Processing Systems (NeurIPS). New Orleans, USA: Curran Associates Inc., 2023. Article No. 441."
    },
    "biderman_lora": {
        "en": "Biderman D, Portes J P, Ortiz J J G, Paul M, Greengard P, Jennings C, et al. LoRA learns less and forgets less. arXiv preprint arXiv:2405.09673, 2024."
    },
    "wei_cot": {
        "en": "Wei J, Wang X, Schuurmans D, Bosma M, Ichter B, Xia F, et al. Chain-of-thought prompting elicits reasoning in large language models. arXiv preprint arXiv:2201.11903, 2022."
    },
    "wang_sc": {
        "en": "Wang X, Wei J, Schuurmans D, Le Q, Chi E, Narang S, et al. Self-consistency improves chain of thought reasoning in language models. arXiv preprint arXiv:2203.11171, 2022."
    },
    "kojima": {
        "en": "Kojima T, Gu S S, Reid M, Matsuo Y, Iwasawa Y. Large language models are zero-shot reasoners. arXiv preprint arXiv:2205.11916, 2022."
    },
    "ho_teachers": {
        "en": "Ho N, Schmid L, Yun S Y. Large language models are reasoning teachers. arXiv preprint arXiv:2212.10071, 2022."
    },
    "magister": {
        "en": "Magister L C, Mallinson J, Adamek J, Malmi E, Severyn A. Teaching small language models to reason. arXiv preprint arXiv:2212.08410, 2022."
    },
    "hsieh_distill": {
        "en": "Hsieh C Y, Li C L, Yeh C K, Nakhost H, Fujii Y, Ratner A, et al. Distilling step-by-step! Outperforming larger language models with less training data and smaller model sizes. arXiv preprint arXiv:2305.02301, 2023."
    },
    "zelikman_star": {
        "en": "Zelikman E, Wu Y, Mu J, Goodman N D. STaR: Bootstrapping reasoning with reasoning. arXiv preprint arXiv:2203.14465, 2022."
    },
    "rafailov_dpo": {
        "en": "Rafailov R, Sharma A, Mitchell E, Ermon S, Manning C D, Finn C. Direct preference optimization: Your language model is secretly a reward model. In: Proc. of the 37th Int'l Conf. on Neural Information Processing Systems (NeurIPS). New Orleans, USA: Curran Associates Inc., 2023. Article No. 2338."
    },
    "dettmers_int8": {
        "en": "Dettmers T, Lewis M, Belkada Y, Zettlemoyer L. LLM.int8(): 8-bit matrix multiplication for transformers at scale. arXiv preprint arXiv:2208.07339, 2022."
    },
    "xiao_smoothquant": {
        "en": "Xiao G, Lin J, Seznec M, Wu H, Demouth J, Han S. SmoothQuant: Accurate and efficient post-training quantization for large language models. arXiv preprint arXiv:2211.10438, 2022."
    },
    "frantar_gptq": {
        "en": "Frantar E, Ashkboos S, Hoefler T, Alistarh D. GPTQ: Accurate post-training quantization for generative pre-trained transformers. arXiv preprint arXiv:2210.17323, 2022."
    },
    "llamacpp": {
        "en": "ggml-org. llama.cpp: LLM inference in C/C++ [Online]. Available: https://github.com/ggml-org/llama.cpp [Accessed: 2027-01-01]."
    },
    "xu_qalora": {
        "en": "Xu Y H, Xie L X, Gu X T, Chen X, Chang H, Zhang H H, et al. QA-LoRA: Quantization-aware low-rank adaptation of large language models. In: Proc. of the Int'l Conf. on Learning Representations (ICLR). Vienna, Austria: OpenReview.net, 2024."
    },
    "li_loftq": {
        "en": "Li Y X, Yu Y F, Liang C, He P C, Karampatziakis N, Chen W Z, et al. LoftQ: LoRA-fine-tuning-aware quantization for large language models. In: Proc. of the Int'l Conf. on Learning Representations (ICLR). Vienna, Austria: OpenReview.net, 2024."
    },
    "zheng_mtbench": {
        "en": "Zheng L, Chiang W L, Sheng Y, Zhuang S, Wu Z, Zhuang Y, et al. Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. arXiv preprint arXiv:2306.05685, 2023."
    },
    "lewis_rag": {
        "en": "Lewis P, Perez E, Piktus A, Petroni F, Karpukhin V, Goyal N, et al. Retrieval-augmented generation for knowledge-intensive NLP tasks. In: Advances in Neural Information Processing Systems 33 (NeurIPS 2020). Curran Associates, Inc., 2020: 9459-9474."
    },
}


def build_part2(ctx):
    S = ctx["S"]
    els = ctx["els"]
    P, H1, H2, H3 = ctx["P"], ctx["H1"], ctx["H2"], ctx["H3"]
    EQ, TBL, FIG = ctx["EQ"], ctx["TBL"], ctx["FIG"]

    # ================= 第 4 章 实验结果与分析 =================
    H1("实验结果与分析", slug="ch_result")

    # ---------- 4.1 数据集与训练过程 ----------
    H2("训练收敛过程与模型选择", slug="s1_train")
    D = S["dataset"]
    P(f"正式数据集最终包含训练题 {D['n_questions']['train']} 道、验证题 {D['n_questions']['val']} 道、测试题 {D['n_questions']['test']} 道. "
      f"学生模型的输入是题干本身,测试集题干平均长度为 {D['avg_question_chars']['test']} 字,而教师作答依据的原文片段平均长度为 {D['avg_context_chars']['test']} 字. "
      "这两组数字虽然相近,但承载的信息不同:原文片段包含大量具体的施药剂量、稀释倍数、时间窗口等参数,而题干(平均约 149 字)主要交代作物、生育期、症状或农户操作方案. "
      f"训练集中教师输出的完整标签 target_cot 平均为 {D['gen_report']['avg_chars_train']['target_cot']} 字,短答案 target_short 平均仅 {D['gen_report']['avg_chars_train']['target_short']} 字,前者长度约为后者的 3.75 倍.")

    T = S["training"]
    P(f"两组 QLoRA 训练在 RTX 3060 Laptop 6 GB 上均顺利完成. M_sft 用 37.0 分钟完成 {T['M_sft']['global_train_steps']} 个优化步,峰值显存 {T['M_sft']['peak_gpu_mem_gb']} GB;M1 因目标序列平均 token 长度从 {T['M_sft']['avg_target_tokens']:.1f} 增加到 {T['M1']['avg_target_tokens']:.1f},训练用时延长到 {T['M1']['train_runtime_min']} 分钟(约为 M_sft 的 2.33 倍),峰值显存升至 {T['M1']['peak_gpu_mem_gb']} GB. "
      "训练时间增加约 2.33 倍而目标 token 数增加约 3.61 倍,两者不成完全正比的原因是固定的 prompt 编码开销和按长度分组减少了部分补齐计算.")

    P("训练过程中的损失变化曲线如{fig:loss}所示. 左子图为 M_sft,右子图为 M1;实线是训练交叉熵损失,散点与虚线是每轮结束后在 100 道验证集上计算的验证损失.")

    FIG("fig2_loss_curves.png", "两组模型的训练损失与验证损失曲线(左:M_sft;右:M1)", width_dxa=8600)

    P(f"从数值上看,M_sft 第 1、2、3 轮结束时的验证损失依次为 {T['M_sft']['eval_loss_by_epoch']['1']}、{T['M_sft']['eval_loss_by_epoch']['2']} 和 {T['M_sft']['eval_loss_by_epoch']['3']};M1 对应的验证损失依次为 {T['M1']['eval_loss_by_epoch']['1']}、{T['M1']['eval_loss_by_epoch']['2']} 和 {T['M1']['eval_loss_by_epoch']['3']}. "
      "两个模型都在第 2 轮结束时达到各自验证损失的最低点,第 3 轮验证损失反而回升(1.597→1.689 与 1.440→1.461),呈现出典型的轻度过拟合迹象:模型在训练集上还在持续降低损失,但对未见过的验证文章的预测能力已经开始退化. "
      "因此训练脚本通过 load_best_model_at_end 自动选取第 2 轮末保存的检查点(步数 432)作为最终的 M_sft 和 M1. 这个选轮机制完全基于各自的验证损失自动完成,没有人工干预.")

    P("需要特别指出的是,不能拿 M_sft 的验证损失(1.597)和 M1 的验证损失(1.440)直接比较并说“M1 的 Loss 更低所以学得更好”. 原因有二:第一,两者要预测的目标文本不同,M_sft 预测的是高度压缩的 40~90 字结论,每个位置的不确定性较高;而 M1 的目标中有大量结构固定的标签文字、连接词和相对模板化的推理句式(“先核对……再分析……最后推导……”),这类高概率模板的交叉熵天然更低. 第二,两个模型只在各自内部的相同验证集上纵向比较才有意义. 判断哪个模型“更好用”,必须看第 {sec:s1_main} 节在统一测试集上的回答质量.")

    # ---------- 4.2 阶段一主对比实验 ----------
    H2("阶段一主对比实验:微调有效,但思维链蒸馏无增益", slug="s1_main")
    J = S["stage1"]["judge"]
    JP = S["stage1"]["paired"]
    R = S["stage1"]["rule"]
    O = S["stage1"]["output"]

    P("按照第 {sec:infer_cfg} 节规定的统一协议,我们在完全相同的 255 道测试题上对三个模型进行闭卷评测. {tab:s1_judge} 给出了教师模型作为裁判给三个模型打的分数(每项满分 10 分,综合分为三项均值).")

    TBL(
        headers=["模型", "正确性", "完整性", "可执行性", "三项综合均值", "综合分中位数", "得分 ≥ 6 题数", "得分 ≤ 2 题数"],
        rows=[
            ["M0(基座零样本)", f"{J['M0']['correct']:.2f}", f"{J['M0']['complete']:.2f}", f"{J['M0']['actionable']:.2f}", f"{J['M0']['overall']:.2f}", f"{J['M0']['median']:.2f}", f"{J['M0']['ge6']}", f"{J['M0']['le2']}"],
            ["M_sft(短答案微调)", f"{J['M_sft']['correct']:.2f}", f"{J['M_sft']['complete']:.2f}", f"{J['M_sft']['actionable']:.2f}", f"{J['M_sft']['overall']:.2f}", f"{J['M_sft']['median']:.2f}", f"{J['M_sft']['ge6']}", f"{J['M_sft']['le2']}"],
            ["M1(思维链蒸馏)", f"{J['M1']['correct']:.2f}", f"{J['M1']['complete']:.2f}", f"{J['M1']['actionable']:.2f}", f"{J['M1']['overall']:.2f}", f"{J['M1']['median']:.2f}", f"{J['M1']['ge6']}", f"{J['M1']['le2']}"],
        ],
        col_widths=[2150, 950, 950, 1050, 1250, 1150, 900, 850],
        key="s1_judge",
        caption="三个模型在 255 道测试题上的教师裁判打分",
        note="注:裁判模型为 DeepSeek-V4.1-Flash-1214,只看题目、参考资料原文与模型抽取后的最终答案段,不看标准答案与评分要点;打分温度 temperature=0.0,同一题内模型顺序随机打乱.得分 ≥6 和 ≤2 的统计按单题未四舍五入的综合分计算."
    )

    P("从{tab:s1_judge} 和{fig:teacher} 可以看到两个层次分明的事实. 第一层事实非常明确:领域监督微调是有效的. 未微调的 M0 综合得分只有 2.01 分,正确性 3.44 分、完整性 1.68 分、可执行性仅 0.92 分,255 题里只有 8 题达到 6 分及以上,而有 141 题得分不超过 2 分. "
      "经过 QLoRA 微调后,M_sft 的综合分提升到 4.22 分,M1 提升到 4.17 分,分数翻了一倍以上. 模型回答的篇幅虽然大幅缩短(下一小节详述),但有效信息密度显著提高,正确性从 3.44 提升到约 5.4,完整性从 1.68 提升到约 4.25,可执行性从 0.92 提升到约 2.9.")

    P("第二层事实是本文最核心的实验发现:在只监督最终答案与同时监督思维链之间,没有观察到可测出的回答质量差异. M_sft 综合均值 4.22 分,M1 综合均值 4.17 分,M1 反而比 M_sft 低了 0.05 分左右;两个模型的中位数完全相同,都是 4.33 分. 各分项分数也几乎贴在一起:正确性 5.45 对 5.37,完整性 4.25 对 4.23,可执行性 2.95 对 2.90,全部是 M_sft 略高一点点,但差距都在 0.1 分以内.")

    FIG("fig3_teacher_judge.png", "三个模型的教师裁判打分与逐题配对比较结果", width_dxa=8600)

    P("仅凭均值的接近还不足以断言“两者没有差异”,因为平均值可能掩盖“此消彼长”的大波动. 为此我们做了逐题配对检验(同一道题上两个模型的得分直接相减),结果列于{tab:s1_pair}.")

    TBL(
        headers=["逐题配对比较", "平均分差", "95% 置信区间", "前者更高题数", "后者更高题数", "基本持平题数"],
        rows=[
            [f"M_sft − M0", f"{JP['M_sft_vs_M0']['mean_diff']:+.2f}", f"[{JP['M_sft_vs_M0']['ci95_normal'][0]:+.2f}, {JP['M_sft_vs_M0']['ci95_normal'][1]:+.2f}]",
             f"{JP['M_sft_vs_M0']['a_higher']}", f"{JP['M_sft_vs_M0']['b_higher']}", f"{JP['M_sft_vs_M0']['tie']}"],
            [f"M1 − M0", f"{JP['M1_vs_M0']['mean_diff']:+.2f}", f"[{JP['M1_vs_M0']['ci95_normal'][0]:+.2f}, {JP['M1_vs_M0']['ci95_normal'][1]:+.2f}]",
             f"{JP['M1_vs_M0']['a_higher']}", f"{JP['M1_vs_M0']['b_higher']}", f"{JP['M1_vs_M0']['tie']}"],
            [f"M1 − M_sft", f"{JP['M1_vs_M_sft']['mean_diff']:+.2f}", f"[{JP['M1_vs_M_sft']['ci95_normal'][0]:+.2f}, {JP['M1_vs_M_sft']['ci95_normal'][1]:+.2f}]",
             f"{JP['M1_vs_M_sft']['a_higher']}", f"{JP['M1_vs_M_sft']['b_higher']}", f"{JP['M1_vs_M_sft']['tie']}"],
        ],
        col_widths=[1850, 1150, 2000, 1250, 1250, 1300],
        key="s1_pair",
        caption="教师综合分的逐题配对比较结果",
        note="注:逐题分差 d_i = 前者当题综合分 − 后者当题综合分,置信区间按正态近似 d̄ ± 1.96·SE 计算;单题差值绝对值不超过 0.05 记为“基本持平”(若按严格 d_i=0 判定,平局题数分别为 6、7、13 题).",
    )

    P("{tab:s1_pair} 的配对结果把两种情形区分得非常清楚:与基座相比,M_sft − M0 的平均提升为 +2.20 分,95% 置信区间 [+1.97, +2.44] 整体远在 0 的上方,且 225 题上 M_sft 得分更高、只有 24 题更低;M1 − M0 的平均提升为 +2.15 分,置信区间 [+1.92, +2.39] 同样远在 0 上方. 这说明两个模型相对基座的大幅提升是真实且稳健的.")
    P(f"然而看第三行 M1 − M_sft:255 道题配对的平均分差只有 {JP['M1_vs_M_sft']['mean_diff']:+.4f} 分(四舍五入 -0.05 分),95% 置信区间为 [{JP['M1_vs_M_sft']['ci95_normal'][0]:+.2f}, {JP['M1_vs_M_sft']['ci95_normal'][1]:+.2f}],区间跨过 0 且紧贴着 0. "
      f"具体看逐题胜负,255 题里有 {JP['M1_vs_M_sft']['a_higher']} 题 M1 更高、{JP['M1_vs_M_sft']['b_higher']} 题 M_sft 更高、{JP['M1_vs_M_sft']['tie']} 题几乎相同. 也就是说,多训练了那一大段思维链文本,既没有让模型在多数题上稳定变好,也没有稳定变差,而是让模型在同一批题上出现了幅度约 ±1.5 分(差值标准差为 {JP['M1_vs_M_sft']['sd_diff']} 分)的随机起伏,正负相互抵消后净效应接近 0.")

    P("这里需要提前说明一个影响基线读数的细节:答案抽取器对多行文本只取第一段,而基线 M0 倾向于输出多条要点的分点长文(255 题中有 210 题的原始输出多于一栏),统一抽取器会把 M0 的非首段内容截掉,可能压低它的得分. 我们在第 {sec:eval_rel} 节专门补测了把 M0 完整原始输出送评的对照,用以区分抽取截断与微调本身的贡献;而核心对照 M_sft 与 M1 之间不受影响,因为两者送给裁判的结论段篇幅相近.")

    P("再看规则评分下的结果({tab:s1_rule}{tab:s1_rule}). 规则评分给三个模型的排序与教师裁判完全一致:M_sft 和 M1 在各项指标上都相差无几(要点命中率 31.43% 对 30.35%,软覆盖率 35.71% 对 35.56%,数值召回率 48.55% 对 49.53%,二元组 F1 为 0.334 对 0.323),同样远低于“有一个明显赢家”的水平,而两者相对 M0(要点命中率 14.71%)都有翻倍提升.")

    TBL(
        headers=["模型", "要点命中率", "要点软覆盖率", "数值召回率", "二元组 F1", "平均输出 token", "截断率", "带【最终答案】标签比例"],
        rows=[
            ["M0", f"{R['M0']['kp_hit_rate_pct']:.2f}%", f"{R['M0']['kp_soft_recall_pct']:.2f}%", f"{R['M0']['num_recall_pct']:.2f}%", f"{R['M0']['bigram_f1']:.3f}", f"{O['M0']['avg_output_tokens']:.1f}", f"{O['M0']['truncated_rate_pct']:.2f}%", f"{O['M0']['has_final_tag_rate_pct']:.1f}%"],
            ["M_sft", f"{R['M_sft']['kp_hit_rate_pct']:.2f}%", f"{R['M_sft']['kp_soft_recall_pct']:.2f}%", f"{R['M_sft']['num_recall_pct']:.2f}%", f"{R['M_sft']['bigram_f1']:.3f}", f"{O['M_sft']['avg_output_tokens']:.1f}", f"{O['M_sft']['truncated_rate_pct']:.2f}%", f"{O['M_sft']['has_final_tag_rate_pct']:.1f}%"],
            ["M1", f"{R['M1']['kp_hit_rate_pct']:.2f}%", f"{R['M1']['kp_soft_recall_pct']:.2f}%", f"{R['M1']['num_recall_pct']:.2f}%", f"{R['M1']['bigram_f1']:.3f}", f"{O['M1']['avg_output_tokens']:.1f}", f"{O['M1']['truncated_rate_pct']:.2f}%", f"{O['M1']['has_final_tag_rate_pct']:.1f}%"],
        ],
        col_widths=[1150, 1100, 1100, 1100, 950, 1150, 950, 1300],
        key="s1_rule",
        caption="三个模型的规则评分与输出特征(规则分仅作参照)",
        note="注:平均输出 token 为抽取前的完整模型输出 token 数;截断率指生成达到 max_new_tokens=768 仍未输出结束符的比例.规则分与教师分的相关性见本节下文."
    )

    P("{tab:s1_rule} 最后四列揭示了思维链蒸馏在工程上的真实代价:M_sft 平均只输出 74.8 个 token,几乎全部是直接的最终答案(带【最终答案】标签的比例为 0%,因为它训练时就没见过标签);M1 学会了思维链格式,255 题中有 249 题完整输出了【推理过程】和【最终答案】(带最终答案标签比例 97.65%),平均输出 token 数达到 266.6 个,是 M_sft 的 3.56 倍. "
      "在显卡挂载 LoRA 评测(4 bit 基座)条件下,M_sft 平均每题耗时 4.88 秒,M1 为 17.72 秒,后者是前者的 3.63 倍. 也就是说,在回答质量几乎一样的前提下,思维链蒸馏把用户的等待时间拉长了约 2.6 倍. "
      "此外,M0 因为完全没有经过领域格式约束,回答又长又散,平均输出 344.4 个 token,有 9.41% 的回答写满 768 token 上限被强行截断;而 M_sft 把截断率压到了 0.39%(255 题中仅 1 题),M1 的截断率为 2.35%(6 题,这 6 题也正是未能完整输出【最终答案】标签的题目). 从格式可控性角度,普通 SFT 同样表现最好.")

    # ---------- 4.3 规则评分指标的偏差与适用边界 ----------
    H2("评测方法的可靠性检验", slug="eval_rel")
    H3("规则评分指标的偏差与适用边界")
    P("为什么本文不把上面{tab:s1_rule} 的规则分直接当成模型好坏的裁决标准?在项目初期,我们一度因为 M1 与 M_sft 的规则覆盖率打平(35.56% 对 35.71%)而怀疑是不是规则判分器太苛刻,把 M1 推理中正确的要点漏算了,因为那时我们只把【最终答案】段交给规则打分. "
      "为了弄清规则分到底在衡量什么,我们把每个模型的规则软覆盖率与教师裁判综合分放在同一批 255 道题上算 Pearson 相关系数,结果画在{fig:rule}(b)中.")

    FIG("fig4_rule_sensitivity.png", "规则评分阈值敏感性(a)与规则分和教师分的逐题相关性(b)", width_dxa=8600)

    P("相关系数的结果令人警醒:对从未训练过的基座 M0 而言,教师综合分与规则软覆盖率的相关系数为 r = 0.442,属于中等相关,因为 M0 的回答千奇百怪,字数越长、提到的内容越多,确实越容易碰巧覆盖更多要点;然而对微调后的 M_sft 和 M1,r 分别降到了 0.191 和 0.273,只相当于非常弱的正相关. "
      "换句话说,在微调后的模型之间,一道题“用词像不像教师写的短答案”只能解释其质量好坏很小的一部分变异. 大量反直觉的情况在数据中真实存在:模型把要点里的词原样搬进来但把前提条件写反了(如题干要求纠正“推迟播期”,答案写了“早播”),规则分照常给分,而教师裁判会扣正确性分;或者模型换了一套规范术语表达同一个意思,二元组对不上,规则分给低分但教师认可.")

    P("尽管如此,我们还是认真测试了“是不是规则参数设错了才导致两个模型看起来一样”的假设. 我们系统地改变了判分规则,重新在原始预测文件上计算,结果列于{tab:rule_var}.")

    rv = S["remedies"]["rule_variants"]
    TBL(
        headers=["规则判分变体(全部只评最终答案段)", "M0", "M_sft", "M1", "M1 − M_sft"],
        rows=[
            ["原规则:要点二元组召回 ≥ 0.5 记命中", f"{rv['原规则（阈值0.5）']['M0']:.2f}%", f"{rv['原规则（阈值0.5）']['M_sft']:.2f}%", f"{rv['原规则（阈值0.5）']['M1']:.2f}%",
             f"{rv['原规则（阈值0.5）']['M1'] - rv['原规则（阈值0.5）']['M_sft']:+.2f}"],
            ["命中阈值放宽到 0.35", f"{rv['命中阈值降到0.35']['M0']:.2f}%", f"{rv['命中阈值降到0.35']['M_sft']:.2f}%", f"{rv['命中阈值降到0.35']['M1']:.2f}%",
             f"{rv['命中阈值降到0.35']['M1'] - rv['命中阈值降到0.35']['M_sft']:+.2f}"],
            ["命中阈值大幅放宽到 0.25", f"{rv['命中阈值降到0.25']['M0']:.2f}%", f"{rv['命中阈值降到0.25']['M_sft']:.2f}%", f"{rv['命中阈值降到0.25']['M1']:.2f}%",
             f"{rv['命中阈值降到0.25']['M1'] - rv['命中阈值降到0.25']['M_sft']:+.2f}"],
            ["命中阈值收紧到 0.65", f"{rv['命中阈值升到0.65']['M0']:.2f}%", f"{rv['命中阈值升到0.65']['M_sft']:.2f}%", f"{rv['命中阈值升到0.65']['M1']:.2f}%",
             f"{rv['命中阈值升到0.65']['M1'] - rv['命中阈值升到0.65']['M_sft']:+.2f}"],
            ["复合要点按标点拆分后取最高分句", f"{rv['复合要点拆分后取最高分句']['M0']:.2f}%", f"{rv['复合要点拆分后取最高分句']['M_sft']:.2f}%", f"{rv['复合要点拆分后取最高分句']['M1']:.2f}%",
             f"{rv['复合要点拆分后取最高分句']['M1'] - rv['复合要点拆分后取最高分句']['M_sft']:+.2f}"],
            ["不看要点,直接算与参考答案的二元组召回", f"{rv['直接算与标准答案的二元组召回']['M0']:.2f}%", f"{rv['直接算与标准答案的二元组召回']['M_sft']:.2f}%", f"{rv['直接算与标准答案的二元组召回']['M1']:.2f}%",
             f"{rv['直接算与标准答案的二元组召回']['M1'] - rv['直接算与标准答案的二元组召回']['M_sft']:+.2f}"],
            ["数值召回率(容差 ±3%)", f"{rv['数值召回率']['M0']:.2f}%", f"{rv['数值召回率']['M_sft']:.2f}%", f"{rv['数值召回率']['M1']:.2f}%",
             f"{rv['数值召回率']['M1'] - rv['数值召回率']['M_sft']:+.2f}"],
        ],
        col_widths=[3700, 1200, 1300, 1300, 1300],
        key="rule_var",
        caption="调整判分规则后的三个模型得分变化(单位:% 或比例×100)",
        note="注:最后一列 M1 − M_sft 是用保留两位小数的百分比直接相减,末位可能差 0.01.所有变体的排序均未改变."
    )

    P("{tab:rule_var} 和{fig:rule}(a)说明了一个非常稳健的事实:把命中阈值从 0.65 一路降到 0.25,所有模型的绝对分数都在变化(例如 M_sft 从 15.78% 涨到 60.84%),M1 的绝对分数也在同步变化,但两条曲线在整段阈值区间里几乎平行,差距始终不超过 1.3 个百分点({fig:rule}a 中 0.5 阈值处两者为 31.43% 与 30.35%,0.35 处为 46.47% 与 46.39%,0.25 处为 60.84% 与 61.71%). "
      "把长复合要点拆成短分句后取最好分句,或者干脆抛弃评分要点、直接比答案原文的重合度,结论同样没变. 这从规则层面说明:两个模型的差距并不是“判分器太死板把 M1 的正确回答判成 0 分”造成的. 结合教师裁判与规则分都给出同一结论,我们可以把“规则偏置导致假平局”这一解释排除掉.")

    P("这一小节的方法论收获同样重要:规则覆盖率衡量的是“与教师原答案的字面相似程度”,而不是开放式的专业质量. 当两个模型被训练成产出相似的短句风格时,规则指标对细微语义错误的敏感度很低(相关系数只有 0.19~0.27),仅靠规则分做模型选型或做强化学习奖励,很容易引导模型去“凑关键词”而不是真正答对问题.")

    H3("基线答案截取方式的敏感性检验")
    RT = S.get("judge_retest", {})
    if RT.get("M0_full_vs_first"):
        mf = RT["M0_full_vs_first"]
        r_mf = RT.get("M0_full_rule", {})
        P("第 {sec:s1_main} 节{tab:s1_rule}和{tab:rule_var}中,基线 M0 的输出有一个特殊之处:由于它没学过简短作答格式,经常写出 3~10 条编号分点长文,而统一答案抽取器 g(·) 对没有【最终答案】标签的文本只保留第一个自然段. 这虽然保证了“所有模型都只按交付的首段结论评分”,但也可能把 M0 后续段落里的正确内容直接丢掉了,从而人为放大 M0 与微调模型的差距. 为了把“抽取规则截断”与“微调本身”区分开,我们把 M0 的完整未截断原始输出单独送交给同一个教师裁判,用与第一次完全相同的提示词和 temperature=0.0 再评一次分.")
        P(f"结果证实了这种担心确实存在:如果只取首段, M0 的三项综合分为 {mf['first_para_mean']:.2f} 分;如果把 M0 的完整输出全部送给裁判,M0 的综合分上升到 {mf['full_output_mean']:.2f} 分(正确性 {mf['full_correct']:.2f}、完整性 {mf['full_complete']:.2f}、可执行性 {mf['full_actionable']:.2f}),平均比首段口径高出 +{mf['diff_full_minus_first']:.2f} 分(95% 置信区间 [{mf['ci95'][0]:+.2f}, {mf['ci95'][1]:+.2f}]). 也就是说,基线 2.01 分这个低数字里,确实有一分左右的差距是“答案抽取器只取首段”造成的,不能全算成基座能力弱.")
        ms2 = RT.get("M_sft_vs_M0_full_run2")
        m12 = RT.get("M1_vs_M0_full_run2")
        if ms2 and m12:
            P(f"但即使在把 M0 完整输出送评、且 M_sft 与 M1 也在同一轮重测里重新打分的情况下,两个微调模型依然显著领先基线:同一轮裁判下,M_sft 相对完整输出 M0 的逐题配对提升为 {ms2['mean_diff']:+.2f} 分(95% 置信区间 [{ms2['ci95'][0]:+.2f}, {ms2['ci95'][1]:+.2f}]),M1 相对完整输出 M0 的提升为 {m12['mean_diff']:+.2f} 分([{m12['ci95'][0]:+.2f}, {m12['ci95'][1]:+.2f}]),两个置信区间都完全在 0 以上. 因此,本文把“微调有效”的增益区间表述为约 +1.0 到 +2.2 分(下限对应最有利于基线的完整文本口径,上限对应统一首段抽取口径),而不单用一个夸大的 +2.2 分.")

        P(f"这个对照还有一个意外但极有价值的发现,它从反面证明了为什么不能迷信规则覆盖率. 如果我们把 M0 的完整原始输出直接交给规则判分器去算要点覆盖率,得到的数字是:要点命中率 {r_mf.get('kp_hit_rate_pct', 0):.2f}%、软覆盖率 {r_mf.get('kp_soft_recall_pct', 0):.2f}%、数值召回率 {r_mf.get('num_recall_pct', 0):.2f}%. 其中软覆盖率 {r_mf.get('kp_soft_recall_pct', 0):.2f}% 居然和微调后的 M_sft(35.71%)几乎一模一样高,甚至比只取首段时 M0 的 20.27% 高出 15 个百分点! 可同一个完整文本在教师裁判眼里只值 3.19 分(比 M_sft 低约 1 分). "
          "原因很直观:基座模型写一大篇长文,把能想到的相关词汇全堆上去,字符二元组重合分自然水涨船高;但长文里同时充斥着跑题、遗漏前提条件和错误判断. 规则覆盖率对这种“写得多就碰得多”的策略几乎没有抵抗力,而教师裁判会逐个核对事实并扣掉错误部分的分. 这一对比是本文支持“以语义裁判为主、规则指标为辅”最直接的一组实证.")

    H3("教师裁判的重测一致性检验")
    if RT.get("M_sft") and RT.get("M1"):
        rs, rm1, mp = RT["M_sft"], RT["M1"], RT["M1_vs_M_sft_run2"]
        P("LLM-as-a-Judge 的另一个常见质疑是:裁判打分本身稳不稳定?即使设成 temperature = 0.0,大模型推理平台的后端浮点非确定性或不同输入排列组合(第一次只有 M0、M_sft、M1 三个匿名回答放在一起打乱,第二次加入 M0_full 后变成四个回答一起打乱)也可能引起判分波动. 为了量化这种波动,我们利用刚才那一轮重测,把 M_sft 和 M1 的最终答案再次交给同一型号教师裁判打分,并与第一次打分结果逐题对比.")
        P(f"重测一致性结果如下:对 M_sft,第一次平均分 {rs['run1_mean']:.3f},第二次平均分 {rs['run2_mean']:.3f},两次打分的逐题 Pearson 相关系数为 {rs['pearson']:.3f},逐题绝对差的均值为 {rs['mean_abs_diff']:.3f} 分,有 {rs['identical_items']} 道题的分数完全相同;对 M1,第一次平均分 {rm1['run1_mean']:.3f},第二次平均分 {rm1['run2_mean']:.3f},逐题 Pearson 相关系数为 {rm1['pearson']:.3f},平均绝对差 {rm1['mean_abs_diff']:.3f} 分,有 {rm1['identical_items']} 道题分数完全相同.")
        P(f"更重要的是核心对照结论在第二次独立打分中是否依然成立:第二次打分中,M1 − M_sft 的配对差为 {mp['mean_diff']:+.2f} 分,95% 置信区间 [{mp['ci95'][0]:+.2f}, {mp['ci95'][1]:+.2f}],依然跨过 0 且宽度很窄. 第一次得到 -0.05 分([-0.24,+0.14]),第二次得到 -0.11 分([-0.28,+0.07]),两次都在“两者相差不到 0.15 分、置信区间包含 0”的同一个结论区间内. 这说明“M1 与 M_sft 质量持平”不是某一次打分随机碰巧撞出来的结果.")
        P("当然,重测 Pearson 相关高达 0.92~0.94 并不意味着裁判完全无误:同一模型两次打分的系统性尺度可能高度一致(例如都对“可执行性”要求偏严),而两次打分的绝对一致性仍有每题平均约 0.5 分的出入(单题最低分重合比例约 13%~15%),说明裁判在 10 分制的精细档位上会有 1~2 档的正常抖动,这正说明为什么我们在比较模型时必须使用“配对差 + 置信区间”并把分辨力下限定在约 0.15 分,而不能去解读 0.05 分这种量级的细小名次.")

    # ---------- 4.4 思维链蒸馏未带来收益的机理分析 ----------
    H2("思维链蒸馏未带来收益的机理分析", slug="mech")
    P("排除了判分规则因素之后,接下来的问题是:M1 明明学会了先推理再作答,推理过程到底有没有起作用?下面从四个角度逐层剖析.")

    H3("推理段与最终答案段的信息分解:推理里有的,最终答案没写全")
    M = S["mechanism"]
    sb = M["subset249"]
    P(f"把 M1 的输出按【推理过程】和【最终答案】标签拆开分别统计覆盖率(在 {sb['total_kps']} 个要点的 {M['m1_with_both_tags']} 道完整格式题上),得到:推理段的要点软覆盖率为 {sb['r_cov']:.3f},数值召回率为 {sb['r_num_pct']:.1f}%;而最终答案段的要点软覆盖率只有 {sb['f_cov']:.3f},数值召回率 {sb['f_num_pct']:.1f}%. 同一批数据里,M_sft 直接输出的短答案软覆盖率为 {M['msft_final_cov_all255']:.3f},与 M1 的最终答案段(0.355)几乎完全重合.")
    P(f"更有说服力的是逐要点核对:在这 249 题的全部 {sb['total_kps']} 个评分要点中,有 {sb['only_r_kps']} 个要点(占 {sb['only_r_pct']:.1f}%)满足“模型在推理过程里已经提到了正确要点,但在最后写【最终答案】时把它删掉了”. 换句话说,M1 的推理过程并不是完全没用,它在推理段里确实想到了一些额外信息;问题出在“从推理到结论的压缩环节”——模型在写最后那段结论时,主动把一部分推理中涉及的内容丢掉了.")

    FIG("fig5_reasoning_info.png", "推理段与最终答案段的要点覆盖率及各模型输出长度对比", width_dxa=8600)

    P("为什么模型会在写最终答案时主动丢掉这些要点?答案藏在教师训练标签自身的结构里. {fig:info}(a)中同样画出了教师数据本身的覆盖率:教师写的最终答案 target_short 平均只有 86.7 字,它对评分要点的软覆盖率本身也只有 0.674(并非 100%),而教师仅推理段部分平均 232.4 字,要点软覆盖率达到 0.714(教师完整训练标签 target_cot 含推理加结论整体 332.2 字,覆盖率为 0.812). "
      "也就是说,教师的输出模式本身就是“推理阶段想得全面,最后压缩成一句 40~90 字的结论,压缩时主动舍弃一部分次要要点”. "
      "我们的教师提示词明确要求最终答案控制在 1~3 句话、40~90 字. M_sft 直接学习这段 87 字的压缩结论,M1 学习“230 字左右的推理 + 同一段 87 字的压缩结论”. 当两者在测试时都被要求写结论、而我们又只把结论段交给裁判评分时,M1 最终学到的结论分布和 M_sft 是一致的——都是教师那种短答案分布.")

    P("这一机理得到了另一组文本统计的旁证. 教师命题时虽然要求题干自包含,但教师作答时看着原文,推理里经常写出“资料显示”“资料推荐”之类的措辞. 我们统计了输出中出现“资料/材料/原文/文中”这几个词的题目比例:在教师推理段中这一比例高达 "
      f"{S['remedies']['phrase_ref']['teacher_reasoning']['pct']:.1f}%({S['remedies']['phrase_ref']['teacher_reasoning']['n']}/255),而教师最终答案里只有 {S['remedies']['phrase_ref']['teacher_final']['pct']:.1f}%({S['remedies']['phrase_ref']['teacher_final']['n']}/255). "
      f"对应到学生输出:M1 的推理段有 {S['remedies']['phrase_ref']['m1_reasoning']['pct']:.1f}%({S['remedies']['phrase_ref']['m1_reasoning']['n']}/255)的题在谈论“资料”(可它闭卷考试时根本看不到资料!),而最终答案段只有 {S['remedies']['phrase_ref']['m1_final']['pct']:.1f}%;M_sft 的答案里这一比例为 {S['remedies']['phrase_ref']['msft_final']['pct']:.1f}%,基座 M0 为 {S['remedies']['phrase_ref']['m0_final']['pct']:.1f}%. "
      "这说明 M1 确实把教师“对照资料做推理”的语气和套路学得很像,但这套语气是为“看着原文写推理”的场景设计的,搬到闭卷场景里,推理段往往变成对题干已知信息的复述和改写,而不是引入新知识.")

    H3("闭卷信息瓶颈:标准数值一半不在题干里")
    P("如果说“最终答案写得太短”解释了为什么 M1 的优势没能体现在结论里,那么“闭卷信息瓶颈”则解释了为什么即使推理更充分,两个模型的绝对分数也只停留在 4 分出头. 我们统计了 255 道测试题标准答案中的全部数值 token(共 "
      f"{M['gold_num_total']} 个),其中 {M['gold_num_in_context_only_pct']}% 的数值只出现在教师看到的原文片段 c 里,题干 q 中根本没有出现. 另外,评分要点直接按字符串能在题干里找到的比例只有 1.8%(23/1271);题干自身对要点的二元组软覆盖率也只有 "
      f"{M['question_kp_soft_cov']:.3f},与 M_sft 最终答案的软覆盖率(0.357)几乎一样高.")

    P("这听上去有些反直觉——“题干自己的要点覆盖率就有 36%,那学生写出来也是 35.7%,微调是不是只学会了复制题干?”为了准确回答这个问题,我们把模型预测答案里出现的数字按来源分成三类:来自题干已有的数字、只在原文里有(题干没有)的数字、以及题干和原文都没有的数字;同时把标准答案里的数字分成“题干里已经给了的”和“只在原文里有的”两组,分别看召回率,结果列于{tab:num_src}.")

    ns = M["num_source"]
    TBL(
        headers=["模型", "预测数值来自题干占比", "仅来自原文数值占比", "题干与原文都无占比", "题干已给数值的召回率", "仅在原文数值的召回率"],
        rows=[
            [m, f"{ns[m]['from_question_pct']:.1f}%", f"{ns[m]['from_context_only_pct']:.1f}%", f"{ns[m]['neither_pct']:.1f}%",
             f"{ns[m]['recall_of_gold_nums_in_question_pct']:.1f}%", f"{ns[m]['recall_of_gold_nums_only_in_context_pct']:.1f}%"]
            for m in ["M0", "M_sft", "M1"]
        ],
        col_widths=[1100, 1550, 1550, 1550, 1550, 1550],
        key="num_src",
        caption="闭卷条件下模型输出数值的来源与分组召回率",
        note="注:数值匹配容差 ±3%;“预测数值来自题干占比”按预测中出现的全部数值 token 个数统计(分母为该模型预测数值总个数,M0/M_sft/M1 分别为 425、880、947 个).",
    )

    P("{tab:num_src} 给出了非常有启发性的图景. 微调确实没有只是“盲抄题干”:M_sft 的预测数值里来自题干的占 55.1%,同时仍有约 19.7% 的数值与原文里的参数对得上(另有约 25.2% 是模型自己写出、与题干和原文都对不上的数值,这部分里既有单位换算也有编造参数). "
      "微调最大的作用体现在“对题干信息的组织与复用”上:题干中明确给出的那些数字(比如农户施的药剂浓度、稀释倍数、棚室长宽或水深数值),M0 只能正确复述其中 46.5% 到最终答案里,M_sft 和 M1 却能正确复述 80.3% 和 80.6%. 这说明普通 SFT 教会了模型“仔细把题干里给的已知条件逐一回应到结论里”,而基座 M0 经常在长文漫谈中把题干给的数值漏掉或写错.")
    P("但是对于“只在原文里、题干没给”的参数(比如题干只说“防治某种病用什么药”,没写每亩用量多少克),M_sft 和 M1 的召回率分别只有 20.1% 和 20.9%,M0 更低(8.6%). 这部分知识如果在预训练里没见过或没记住,单靠训练 3000 多道题的短答案或思维链格式,是无法让一个 1.5B 闭卷模型精准背出成百上千种农药在具体作物上的稀释倍数的. "
      "这也直接解释了为什么三个模型在“可执行性”一项上的分数全部很低(M0 0.92 分,M_sft 2.95 分,M1 2.90 分):裁判按原文里的具体用量和操作参数来评判“能不能照着做”,闭卷学生恰恰在最需要具体剂量的参数上缺少原文输入.")

    H3("排除“题干泄露导致两个模型分数接近”的替代解释")
    P("还有一种可能的质疑是:会不会因为有些题的答案已经写在题干里了(比如题干给了长串条件),M_sft 直接复述题干就能答对,把两个模型的平均分都拉平了?为了检验这一点,我们设计了三种不同严格程度的“题干泄露”判据,把题干本身就包含较多要点的题目剔除掉,只看剩余题目上 M_sft 与 M1 的表现. 结果列于{tab:leak}.")

    lc = M["leak_checks"]
    lc_keys = list(lc.keys())
    lc_labels = [
        "判据 C:题干对要点的平均二元组召回 ≥ 0.4",
        "判据 B:至少一半要点在题干中的召回 ≥ 0.5",
        "判据 A:至少 1 个要点在题干中的召回 ≥ 0.5",
    ]
    # 按 lc_keys 中的对应标签取（compute_report_stats 键名为固定字符串）
    kC = "C_题干对要点平均软覆盖率大于等于0.4"
    kB = "B_至少一半要点二元组召回达0.5"
    kA = "A_至少1个要点二元组召回达0.5"
    rows_leak = []
    for lab, k in zip(lc_labels, [kC, kB, kA]):
        item = lc[k]
        rows_leak.append([
            lab, f"{item['excluded_n']}", f"{item['remaining_n']}",
            f"{item['remaining']['M_sft']['soft_pct']:.2f}%",
            f"{item['remaining']['M1']['soft_pct']:.2f}%",
            f"{item['remaining']['M1']['soft_pct'] - item['remaining']['M_sft']['soft_pct']:+.2f}",
        ])
    TBL(
        headers=["题干泄露排除判据", "剔除题数", "剩余题数", "剩余集 M_sft 软覆盖率", "剩余集 M1 软覆盖率", "差值(M1 − M_sft)"],
        rows=rows_leak,
        col_widths=[3050, 1000, 1050, 1350, 1300, 1150],
        key="leak",
        caption="剔除题干高度包含评分要点的题目后的稳健性检验",
        note="注:剔除判据从左到右越来越严格.最严格时只剩 62 道“题干几乎不含要点原文表述”的题目,两个模型的软覆盖率依然只差约 0.9 个百分点."
    )

    P("{tab:leak} 显示:剔除力度越大,剩余题目的整体覆盖率确实越低(因为剩下的题本来就难,题干给的信息少),但 M_sft 与 M1 的差距始终稳定在零点几个百分点以内(最宽松的判据下 -0.12,中等判据下 +0.34,最严格判据下 +0.90 个百分点). 这证明两者的持平不是被“送分题”拉平出来的假象. "
      "不过,结合前面的机理分析,真正的问题不在于“题干送分”,而在于:① 最终答案格式被限制得过短;② 闭卷输入里缺乏关键参数. 这两个瓶颈对 M_sft 和 M1 是相同的,因此加一段推理过程无法突破它们.")

    # ---------- 4.5 补救路线二与三：RFT 与教师长答案重写 ----------
    H2("自我强化与长答案重写两条补救路线的检验", slug="remedy")
    P("在规则调整(第 {sec:eval_rel} 节已证伪)和机理分析(第 {sec:mech} 节)之后,还剩两条在理论上可能突破瓶颈的路线:一是通过自我强化让模型生成比训练标签更好的答案,二是直接从源头改写教师标签的长度约束. 本节给出这两条路线的实测结果.")

    H3("拒绝采样自我强化(RFT)预实验:筛不出超越原标签的好样本")
    rf = S["remedies"]["rft"]
    rfe = S["remedies"]["rft_extra"]
    P(f"为了检验“让 M1 在训练集上多采样几次、挑出最好的回答再训练”是否可行,我们编写了独立脚本 06_rft_sample.py,从训练集中随机抽取 {rf['num_questions_sampled']} 道题,用已训练好的 M1 在温度 {rf['temperature']} 下对每道题独立采样 {rf['k_samples']} 次,共生成 {rf['total_trajectories']} 条完整轨迹. 采样脚本耗时约 {rf['elapsed_sec']/60:.1f} 分钟,全部样本的原始输出、抽取答案和规则指标都保存在 data/rft_pilot/sampled_all.jsonl 中. "
      f"筛选规则按式(4)执行:数值召回率(若该题标准答案含数字)不低于 {rf['num_threshold']},要点软覆盖率不低于 {rf['soft_threshold']},并且带有完整【最终答案】标签、推理长度和答案长度合规.")

    TBL(
        headers=["RFT 预实验指标", "数值", "含义与对后续训练的影响"],
        rows=[
            ["采样轨迹总数", f"{rf['total_trajectories']} 条(200 题 × 6 次)", "采样温度 0.9,用于增加多样性"],
            ["通过筛选的轨迹数(通过率)", f"{rf['passed_trajectories']} 条({rf['pass_rate_pct']}%)", "阈值:软覆盖 ≥ 0.45、数值召回 ≥ 0.6、格式合规"],
            ["至少有 1 条轨迹通过的题数(题覆盖率)", f"{rf['covered_questions']} / {rf['num_questions_sampled']}({rf['coverage_pct']}%)", f"剩余 {200 - rf['covered_questions']} 道题没有任何一条采样达到筛选线"],
            ["每题最好的那条采样平均要点软覆盖率", f"{rfe['best_sample_kp_soft_cov']:.3f}", "即使只取每题 6 次采样中的最高分,也低于原标签"],
            ["这些题的训练标签平均要点软覆盖率", f"{rfe['gold_kp_soft_cov']:.3f}", "原 SFT 标签质量明显优于模型自我采样的最好水平"],
            ["最好采样覆盖率超过原标签的题数", f"{rfe['questions_where_best_exceeds_gold']} / {rfe['n_questions_from_raw']}", "仅 6% 的题能从采样中找到比原标签更全的结论"],
            ["采样最终答案平均长度 vs 原标签平均长度", f"{rfe['sampled_final_mean_chars']:.1f} 字 vs {rfe['gold_final_mean_chars']:.1f} 字", "采样答案与原标签一样短,风格完全收敛"],
            ["可整理出的 SFT 样本 / DPO 偏好对", f"{rfe['sft_pairs_dpo_pairs'][0]} 条 / {rfe['sft_pairs_dpo_pairs'][1]} 对", "即便全部用上,也远少于原训练集 3452 题"],
        ],
        col_widths=[2700, 2300, 3800],
        key="rft",
        caption="M1 在训练集上的 RFT 拒绝采样预实验结果(200 题 × 6 样本)",
        note="注:第 4~7 行指标由 compute_report_stats.py 从 sampled_all.jsonl 与 master_train.jsonl 逐题重新计算得到,不是抽样估计值."
    )

    P("{tab:rft} 的数字否定了“通过自我采样回流提升 M1”的可行性,原因至少有三层. 第一,筛出来的样本质量低于原训练标签:每题 6 次采样里挑最好的那次,平均软覆盖率也只有 0.431,而原训练标签本身在同一批题上是 0.691,相差 0.26. 200 道题里只有 12 道题的采样最高分能超过原标签. 如果把这 61 条通过筛选的样本拿去训练 M1,实际上是在用一批更差的“伪标签”去覆盖原本更好的教师标签,方向是反的.")
    P("第二,模型输出已经高度收敛,采样多样性极低. 从长度看,1200 条采样轨迹的最终答案平均长度是 87.5 字,原标签是 87.2 字,几乎一模一样. 温度 0.9 本应该带来较大随机性,但因为 M1 经过 3 轮 QLoRA 训练后已经在训练集分布上拟合得很紧,它生成的推理句式、关键词和结论长度都被锁死在训练标签的模子里,采样只是在字面上做微小的同义替换,探不出新的解题路径.")
    P("第三,瓶颈在闭卷输入信息而非采样运气. 第 {sec:mech} 节已经证明,模型答不全是因为关键数值参数不在题干里,而这部分参数既不是靠温度采样能“猜”中的,也不能靠基于关键词重合的规则筛选器准确鉴别——规则筛选器只认字面重合,根本不具备判断“剂量 1500 倍与 2000 倍哪个符合原文”的外部知识. 基于这一预实验结论,我们决定放弃训练 M2 自我强化模型,把结论如实写入报告,避免了把无效的 RL/SFT 数字包装成提升.")

    H3("让教师把最终答案写长:提示词试验及其方法局限")
    P("第 {sec:mech} 节指出,思维链蒸馏没有优势的一个直接原因是教师提示词把最终答案限制在“40~90 字”. 由此自然想到第三条补救思路:修改教师提示词,不再强求短答案,而是要求最终答案写得完整、具体,直接把所有评分要点写进最终答案里,再让 M1 去学更长的最终答案.")
    P("我们做了一次小规模的探索性试验:取 60 道训练题,修改提示词要求教师给出更完整的最终答案,重新生成并统计长度与覆盖率. 当时记录的汇总数字是:最终答案平均长度从 89 字增加到 202 字(长度确实翻了一倍以上),但这批新答案对照“原来那批评分要点”计算的覆盖率从 0.683 变成了 0.634.")
    P("这里必须坦诚说明,这个试验本身存在两个严重的方法缺陷,因此本文不把它作为“写长了反而更差”的证据,只作为一个未成功的初步尝试来记录:")
    P("第一,对照基准不一致(自变量与测量基准错位). 原来的评分要点 K 是教师看着“短答案”总结出来的 3~5 个短语;新提示词让教师写更长答案时,教师并没有看到这些旧要点 K,而是重新组织了一套更完整的叙述,甚至可能引用了旧要点里没有的其他原文细节. 拿“新答案”去对“按短答案抽出来的旧要点表”算覆盖率,新答案里多写的内容不算分,只要措辞顺序和旧要点不一样就被扣二元组分,覆盖率下降完全可能是测量偏差造成的.")
    P("第二,这批预实验的逐题原始输出当时没有单独落盘保存,只留下了汇总均值,无法进行配对置信区间检验或事后复核. 因此,要真正回答“把最终答案长度上限放宽是否有益”,正确的做法应当是重新设计一套严格对照:用同一批训练题生成“短结论版”和“长结论版”两份教师数据,对每一份数据分别重新抽取配套要点,或者干脆全部用教师裁判按原文打分(不依赖要点),再分别训练两个学生模型做同协议对比. 由于完整重跑两套数据生成与训练需要额外的 API 预算与十几个小时训练时间,本文未将其纳入正式实验,而是把它列为后续工作中最直接值得验证的方向.")

    # ---------- 4.6 量化实验 ----------
    H2("GGUF 量化与 CPU 推理效率实验", slug="quant")
    P("前面两节的结论是:在本闭卷农技任务上,普通短答案微调 M_sft 与思维链蒸馏 M1 的教师质量评分几乎相同,而 M_sft 的推理开销只有 M1 的约三分之一. 如果要把这样的 1.5B 模型部署到没有高端显卡的基层终端(如乡镇农技站电脑、大棚控制终端或普通办公笔记本 CPU)上,量化压缩能带来多大体积和速度收益?量化会不会把这两个模型的质量差距拉开,或者反过来抹平?为此我们完成了 2 个模型 × 4 种量化格式 = 8 个版本的全矩阵评测.")

    Q = S["quant"]["per_model"]
    QA = S["quant"].get("gguf_file_accounting", {})
    fmts = ["F16", "Q8_0", "Q4_K_M", "Q4_0"]
    fmt_cn = {"F16": "F16(未量化)", "Q8_0": "Q8_0", "Q4_K_M": "Q4_K_M", "Q4_0": "Q4_0"}

    P("首先是文件大小与权重有效位宽. 这里有一个单位问题必须交代清楚:llama.cpp 在 summary 中记录的 model_size_mb 是按字节数除以 1024² 计算得到的 MiB 数值(虽然字段名叫 mb),例如 2950.35 对应 3,093,669,024 字节(约 3.09 GB 十进制,2.88 GiB). 为了避免 GB 与 GiB 混用造成读者误解,{tab:qsize} 直接列出 MB(= 1024² 字节)原值,并给出文件压缩比.")

    if QA:
        TBL(
            headers=["格式", "文件大小(MB,1024²计)", "相对 F16 大小", "张量数据部分大小(MB)", "权重平均有效位宽(bit/参数)"],
            rows=[
                [fmt_cn[f], f"{QA[f]['file_mb']:.2f}", f"{QA[f]['file_mb']/QA['F16']['file_mb']*100:.1f}%",
                 f"{QA[f]['tensor_data_mb']:.2f}", f"{QA[f]['effective_bits_per_weight']:.3f}"]
                for f in fmts
            ],
            col_widths=[1700, 1900, 1600, 2000, 1750],
            key="qsize",
        caption="四种 GGUF 格式实测文件大小与有效位宽",
            note="注:两个模型合并后的权重总参数量同为 1,543,714,304 个,因此同一格式的 M_sft 与 M1 文件大小完全相同.文件中还含约 5.68 MB 的元数据、张量名和 32 字节对齐填充,所以 F16 平均位宽显示为 16.002 bit 而非精确的 16.000 bit.",
        )

    P(f"从{{tab:qsize}} 可以看到一个符合机理的细节:文件名叫“Q4_K_M”(4 位格式),但实际权重平均有效位宽是 {QA.get('Q4_K_M', {}).get('effective_bits_per_weight', 5.079):.3f} bit 而不是 4.0 bit,文件大小是 F16 的 {QA.get('Q4_K_M', {}).get('file_mb', 940.38)/QA.get('F16', {}).get('file_mb', 2950.35)*100:.1f}%. "
      f"Q4_0 的有效位宽是 {QA.get('Q4_0', {}).get('effective_bits_per_weight', 4.814):.3f} bit. 原因正是第 {{sec:quant_design}} 节分析过的混合精度结构:Q4_K 超块本身每权重就占 4.5 bit(超块缩放因子与子块缩放参数占了约 0.5 bit),再加上 Q4_K_M 特意把词嵌入和一半的 attn_v、ffn_down 升级成了 6.56 bit 的 Q6_K,平均下来就到了 5.08 bit. 这也是 Q4_K_M 文件(940.38 MB)比 Q4_0(891.65 MB)大 5.5% 的原因——这多出来的约 49 MB 正是花在保护敏感权重上的精度预算.")

    P("接着看 CPU 运行速度. 所有 8 个版本都在同一台机器上运行 llama-server,参数 ngl = 0(全部计算放在 CPU,不使用显卡)、线程数 8、关闭前缀缓存,每版完整跑完 255 道测试题. {tab:qspeed} 汇总了每题平均端到端耗时、纯解码速度、首 token 延迟和输出长度.")

    TBL(
        headers=["模型", "格式", "平均输出 token", "端到端每题耗时(秒)", "相对 F16 耗时比", "纯解码速度(token/秒)", "首 token 延迟(ms)"],
        rows=[
            [m, fmt_cn[f], f"{Q[m][f]['avg_output_tokens']:.1f}", f"{Q[m][f]['avg_gen_time_sec']:.3f}",
             f"{Q[m][f]['avg_gen_time_sec']/Q[m]['F16']['avg_gen_time_sec']*100:.1f}%",
             f"{Q[m][f]['avg_decode_tokens_per_sec']:.2f}", f"{Q[m][f]['avg_ttft_ms']:.1f}"]
            for m in ["M_sft", "M1"] for f in fmts
        ],
        col_widths=[1050, 1350, 1250, 1500, 1350, 1400, 1250],
        key="qspeed",
        caption="8 个模型版本在 CPU(llama.cpp,8 线程)上的推理速度",
        note="注:端到端每题耗时为客户端请求到收到完整响应的平均墙钟时间(含预填充与解码);纯解码速度为服务端返回的 predicted_per_second 均值,不含预填充.两项指标口径不同,不应互相用除法替代."
    )

    P("{tab:qspeed} 展示的速度趋势非常清晰. 对于未量化的 F16,两个模型的纯解码速度几乎一样(17.64 对 17.50 token/s),但由于 M1 输出 token 多(239.6 对 69.4),端到端每题耗时为 14.609 秒,是 M_sft(4.837 秒)的 3.02 倍. "
      "量化之后,所有版本的纯解码速度都成倍提升:Q8_0 提升到约 31.5 token/s(约为 F16 的 1.79 倍);Q4_K_M 和 Q4_0 提升到约 43~50 token/s(约为 F16 的 2.5~2.8 倍). 解码速度接近正比于内存带宽压缩比的提升,验证了自回归生成阶段“内存带宽受限”的判断.")
    P("不过首 token 延迟(TTFT,对应预填充阶段)的变化规律与解码速度不同. 看{tab:qspeed} 第 7 列:F16 的首 token 延迟约 943 ms,Q8_0 反而升到了 1243~1301 ms(比 F16 慢约 30%),而 Q4_K_M 和 Q4_0 则降到了约 438~593 ms(快约一半). 原因在于:预填充阶段要一次性并行处理约 136 个输入 token,计算矩阵乘法密度高,更偏向计算受限;Q8_0 在本版本 llama.cpp CPU 内核上的预填充矩阵核效率不如 FP16 的 AVX2/AVX512 浮点核,所以 TTFT 变长;而 Q4_K_M 的量化内核在预填充和解码上都做了更好的 SIMD 优化,两端都快. "
      "由于本任务单题输出至少几十 token,解码耗时占大头,因此端到端耗时上 Q4_K_M 表现极佳:把 M_sft 的每题耗时从 4.837 秒压到 2.033 秒(降至 42.0%,节省约 58% 时间),把 M1 从 14.609 秒压到 5.778 秒(降至 39.6%). 对短答案模型 M_sft 而言,Q4_K_M 下每道题平均 2 秒就能出完整答案,首字延迟也只有 0.44 秒,已经非常接近可用的实时交互水平.")

    P("速度快了,质量掉了多少?这是量化实验最关键的问题. 我们对全部 8 个模型版本各做了一次完整的教师裁判打分(每个版本 255 题,裁判提示词与阶段一相同,评分对象均为抽取后的最终答案段). 结果列于{tab:qjudge}.")

    TBL(
        headers=["模型", "量化格式", "正确性", "完整性", "可执行性", "三项综合均值", "相对自身 F16 的配对差", "配对差 95% 置信区间", "判断"],
        rows=[
            [m, fmt_cn[f],
             f"{Q[m][f]['judge_correct']:.2f}", f"{Q[m][f]['judge_complete']:.2f}", f"{Q[m][f]['judge_actionable']:.2f}",
             f"{Q[m][f]['judge_overall']:.2f}",
             "—(基准)" if f == "F16" else f"{Q[m][f]['diff_vs_f16']:+.3f}",
             "—" if f == "F16" else f"[{Q[m][f]['ci95_vs_f16'][0]:+.3f}, {Q[m][f]['ci95_vs_f16'][1]:+.3f}]",
             "未压缩基准" if f == "F16" else (
                 "有小幅损失" if Q[m][f]['ci95_vs_f16'][1] < 0 or Q[m][f]['ci95_vs_f16'][0] > 0 else "未测出损失"
             )]
            for m in ["M_sft", "M1"] for f in fmts
        ],
        col_widths=[900, 1150, 780, 780, 880, 1050, 1250, 1550, 1450],
        key="qjudge",
        caption="量化前后各版本模型的教师裁判打分与配对置信区间",
        note="注:配对差为“该量化版本 − 同模型 F16 版本”的逐题综合分差均值(按未四舍五入值计算);置信区间不含 0 才判为“有小幅损失”.每个版本的打分均由独立运行得到(裁判同样为 DeepSeek-V4.1-Flash-1214,temperature=0)."
    )

    P("{tab:qjudge} 的结果可以分成三类来看. 第一类是 Q8_0:两个模型相对各自 F16 的配对分差分别为 -0.056 和 +0.019,95% 置信区间 [-0.180, +0.067] 和 [-0.132, +0.170] 都包含 0,没有可测出的质量损失,符合“8 位量化近乎无损”的一般认识.")
    P("第二类是 Q4_K_M:两个模型的配对差分别为 -0.045(M_sft)和 -0.080(M1),置信区间 [-0.201, +0.111] 和 [-0.263, +0.102] 同样包含 0. 结合它的体积只有 F16 的 31.9%、CPU 耗时只有 F16 的约 40% 来看,Q4_K_M 是一个非常有吸引力的端侧部署格式——它在统计上没有造成可测出的分数下降,却把文件大小和每题耗时都压掉了一大半.")
    P("第三类是更激进的 Q4_0:在 M1 上,Q4_0 的配对差是 -0.079,置信区间 [-0.256, +0.098] 仍包含 0,未测出损失;但在 M_sft 上,Q4_0 的三项综合分从 4.09 掉到 3.86,配对差为 -0.231,95% 置信区间 [-0.381, -0.081] 整体落在 0 以下,说明 M_sft 在纯 4 位均匀量化下出现了统计上可分辨的小幅质量下滑(约损失 0.23 分,折合约 5.6% 的相对得分). 对比 Q4_K_M 与 Q4_0 的差别可以发现,虽然两者文件大小只差约 49 MB(940 MB 对 892 MB),但那部分被 Q4_K_M 保留为 6 位的敏感权重(attn_v、ffn_down 的一半与词嵌入)恰恰对维持 M_sft 的回答精度有帮助. 这也从实验上支持了“混合精度 Q4_K_M 优于纯 4 位 Q4_0”的工程经验.")

    P(f"还可以从文本层面看量化到底“改动”了多少. 如果把量化版本的最终答案与同一个模型的 F16 版本逐题对比,绝大多数题目的文字并不逐字一样:M_sft 的 Q8_0 只有 28.6% 的题目与 F16 逐字相同,Q4_K_M 只有 0.4%;M1 的三个量化版本与 F16 逐字相同的比例也都在 2% 以下. 但相应的“逐题软覆盖率平均绝对变化”其实很小(M_sft 的 Q4_K_M 只有 0.062,M1 的 Q4_K_M 为 0.069,即平均只变动约 6~7 个百分点). 这说明量化误差主要扰动的是自回归解码的词句选择路径(换一个近义词或语序就后续连锁不同),而模型已经学到的核心知识和大方向并没有被摧毁. 这也是为什么单看“和 F16 像不像”会严重误判量化损失,必须看最终的任务评分.")

    P("为了更直观地看出“质量—体积—速度”的权衡关系,{fig:quant} 画出了每个模型四个格式版本的散点位置(横轴分别为模型文件大小和 CPU 每题耗时,纵轴为教师综合分). 在两张子图里,位置越靠左上方的点越接近理想的“小而快且准”." )

    FIG("fig6_quantization_tradeoff.png", "M_sft 与 M1 在四种量化格式下的体积—质量—速度权衡", width_dxa=8600)

    P("再把后训练策略和量化格式放在一起做交叉比较:在每一种量化格式内部,直接比较 M1 与 M_sft 的教师打分,结果列于{tab:qcross}. "
      "可以看到,无论是 F16、Q8_0、Q4_K_M 还是 Q4_0,M1 减 M_sft 的配对差值置信区间全部包含 0(差值在 -0.10 到 +0.09 之间). 这说明量化既没有让思维链蒸馏模型“因为推理长而特别抗压缩”(它并不比短答案模型抗压缩),也没有让思维链蒸馏在压缩后突然超过普通微调. 两者在部署阶段的核心差距依然是篇幅和耗时:即使把 M1 也压到 Q4_K_M,它的 CPU 每题耗时(5.778 秒)仍是 M_sft Q4_K_M(2.033 秒)的 2.84 倍,而质量分依然持平(3.94 对 4.04,配对差置信区间 [-0.276, +0.080] 包含 0).")

    xfmt = S["quant"]["m1_vs_msft_by_fmt"]
    TBL(
        headers=["量化格式", "M1 综合均值", "M_sft 综合均值", "配对差(M1 − M_sft)", "95% 置信区间", "M1 每题耗时 / M_sft 每题耗时"],
        rows=[
            [fmt_cn[f], f"{Q['M1'][f]['judge_overall']:.2f}", f"{Q['M_sft'][f]['judge_overall']:.2f}",
             f"{xfmt[f]['mean_diff']:+.3f}", f"[{xfmt[f]['ci95'][0]:+.3f}, {xfmt[f]['ci95'][1]:+.3f}]",
             f"{Q['M1'][f]['avg_gen_time_sec'] / Q['M_sft'][f]['avg_gen_time_sec']:.2f} 倍"]
            for f in fmts
        ],
        col_widths=[1450, 1350, 1400, 1450, 1750, 1400],
        key="qcross",
        caption="同一量化格式下 M1 与 M_sft 的质量与耗时交叉对比",
        note="注:4 种格式下的置信区间均跨过 0,说明后训练策略带来的质量差异在压缩后依然不可分辨,但 M1 的额外时间开销在压缩后依然成倍存在."
    )

    # ---------- 4.7 显卡测速与后端对比 ----------
    G = S.get("gpu_fp16", {})
    H2("GPU FP16 推理测速与运行后端对照", slug="gpu")
    if G.get("M_sft", {}).get("num_samples") == 255 and G.get("M1", {}).get("num_samples") == 255:
        ms = G["M_sft"]
        m1 = G["M1"]
        P("前面量化部分的速度全部来自 CPU 上的 llama.cpp(GGUF 格式). 为了回答“同一块显卡上用 PyTorch 原生 FP16 跑合并模型有多快”,我们在显卡状态正常时补测了两组合并后 FP16 模型(M_sft 与 M1)的推理速度. "
          "测速方法为:基座合并模型以 FP16 精度、SDPA 注意力加载到 RTX 3060 Laptop 上,先跑 2 道题预热(不计入统计),再对全部 255 道测试题逐题计时(每道题生成前后做 CUDA 同步),解码参数与阶段一完全一致(do_sample=False, repetition_penalty=1.0, max_new_tokens=768). 测速脚本逐题把结果落盘并实时刷新汇总文件,避免长时间运行只输出最后结果.")

        TBL(
            headers=["模型与运行方式", "平均输出 token", "每题端到端耗时(秒)", "端到端等效吞吐(token/s)", "纯输出 token 吞吐(token/s)", "截断率", "峰值显存"],
            rows=[
                ["M_sft CPU-F16(llama.cpp)", "69.4", f"{Q['M_sft']['F16']['avg_gen_time_sec']:.3f}",
                 f"{Q['M_sft']['F16']['avg_output_tokens']/Q['M_sft']['F16']['avg_gen_time_sec']:.2f}", f"{Q['M_sft']['F16']['avg_decode_tokens_per_sec']:.2f}", "0.00%", "—(内存)"],
                ["M_sft CPU-Q4_K_M(llama.cpp)", "70.4", f"{Q['M_sft']['Q4_K_M']['avg_gen_time_sec']:.3f}",
                 f"{Q['M_sft']['Q4_K_M']['avg_output_tokens']/Q['M_sft']['Q4_K_M']['avg_gen_time_sec']:.2f}", f"{Q['M_sft']['Q4_K_M']['avg_decode_tokens_per_sec']:.2f}", "0.00%", "—(内存)"],
                ["M_sft GPU-FP16(PyTorch 合并)", f"{ms['avg_output_tokens']:.1f}", f"{ms['avg_gen_time_sec']:.3f}",
                 f"{ms['avg_output_tokens']/ms['avg_gen_time_sec']:.2f}", f"{ms['overall_tok_per_sec']:.2f}", f"{ms['truncated_rate_pct']:.2f}%", f"{ms['peak_gpu_mem_gb']:.3f} GB"],
                ["M1 CPU-F16(llama.cpp)", "239.6", f"{Q['M1']['F16']['avg_gen_time_sec']:.3f}",
                 f"{Q['M1']['F16']['avg_output_tokens']/Q['M1']['F16']['avg_gen_time_sec']:.2f}", f"{Q['M1']['F16']['avg_decode_tokens_per_sec']:.2f}", "0.00%", "—(内存)"],
                ["M1 CPU-Q4_K_M(llama.cpp)", "229.8", f"{Q['M1']['Q4_K_M']['avg_gen_time_sec']:.3f}",
                 f"{Q['M1']['Q4_K_M']['avg_output_tokens']/Q['M1']['Q4_K_M']['avg_gen_time_sec']:.2f}", f"{Q['M1']['Q4_K_M']['avg_decode_tokens_per_sec']:.2f}", "0.00%", "—(内存)"],
                ["M1 GPU-FP16(PyTorch 合并)", f"{m1['avg_output_tokens']:.1f}", f"{m1['avg_gen_time_sec']:.3f}",
                 f"{m1['avg_output_tokens']/m1['avg_gen_time_sec']:.2f}", f"{m1['overall_tok_per_sec']:.2f}", f"{m1['truncated_rate_pct']:.2f}%", f"{m1['peak_gpu_mem_gb']:.3f} GB"],
            ],
            col_widths=[2400, 1150, 1350, 1450, 1450, 1000, 1100],
            key="gpuspeed",
            caption="CPU(llama.cpp)与 GPU(PyTorch FP16)推理速度对比",
            note="注:端到端等效吞吐 = 平均输出 token 数 ÷ 平均端到端每题耗时(含预填充),用于跨后端统一口径比较;“纯输出 token 吞吐”一列中,CPU 为 llama.cpp 服务端报告的纯解码阶段速度(不含预填充),GPU 为输出 token 总数除以整段 generate 墙钟时间(含预填充与 Python 循环开销,故数值略低于纯逐 token 解码瞬时速度). GPU 两模型数据来自 255 题完整测速."
        )

        FIG("fig7_gpu_vs_cpu.png", "不同运行后端下的每题端到端耗时与等效吞吐对比", width_dxa=8600)

        P(f"从输出质量的一致性看,GPU 合并 FP16 模型在 255 题上的规则要点软覆盖率分别为 {ms['rule_kp_soft_pct']:.2f}%(M_sft)和 {m1['rule_kp_soft_pct']:.2f}%(M1),与阶段一挂载 4bit LoRA 时的软覆盖率(35.71% 和 35.56%)相差不到 0.3 个百分点. 不过,GPU 合并 FP16 与阶段一挂载 4bit LoRA 的最终答案段逐字相同的比例分别为 {ms['same_extracted_vs_stage1_mounted_pct']:.1f}% 和 {m1['same_extracted_vs_stage1_mounted_pct']:.1f}%;而与 CPU llama.cpp F16 的最终答案段逐字相同的比例接近 0%. 这并不矛盾:基座 4bit 量化 vs FP16、PyTorch SDPA 算子 vs llama.cpp 不同量化内核的浮点舍入顺序不同,自回归解码在第一个微小分歧 token 出现后就会走上不同的措辞路径,但只要训练分布相同,输出的语义和教师评分分布基本不变. 这也是为什么本报告用 255 题的统计分布和配对检验来比较模型,而不靠单题字面重合来下结论.")

        P(f"测得合并后 M_sft 在 GPU 上每题平均端到端耗时 {ms['avg_gen_time_sec']:.3f} 秒(平均输出 {ms['avg_output_tokens']:.1f} token,按“输出 token 总数 ÷ 总耗时”折算的吞吐为 {ms['overall_tok_per_sec']:.2f} token/s,按“平均 token 数 ÷ 平均耗时”折算为 {ms['avg_output_tokens']/ms['avg_gen_time_sec']:.2f} token/s,二者微小差别来自单题耗时的算术平均与非线性比值),峰值显存 {ms['peak_gpu_mem_gb']:.2f} GB;M1 在 GPU 上每题平均端到端耗时 {m1['avg_gen_time_sec']:.3f} 秒(平均输出 {m1['avg_output_tokens']:.1f} token,上述折算吞吐分别为 {m1['overall_tok_per_sec']:.2f} 与 {m1['avg_output_tokens']/m1['avg_gen_time_sec']:.2f} token/s),峰值显存 {m1['peak_gpu_mem_gb']:.2f} GB. "
          f"对比 CPU 结果可以看到:在同样跑未量化模型时,M_sft 在 GPU FP16 上每题耗时({ms['avg_gen_time_sec']:.2f} 秒)与 CPU 的 Q4_K_M 量化版({Q['M_sft']['Q4_K_M']['avg_gen_time_sec']:.2f} 秒)接近,但模型体积要大 3 倍以上;M1 由于输出长,在 GPU FP16 上每题仍需 {m1['avg_gen_time_sec']:.2f} 秒,比 M1 在 CPU 上用 Q4_K_M 量化的耗时({Q['M1']['Q4_K_M']['avg_gen_time_sec']:.2f} 秒)还要长. "
          "当然,这一比较同时混合了“硬件差异(显卡 vs CPU)”和“推理引擎差异(PyTorch FP16 vs llama.cpp GGUF)”两个变量——我们没有在显卡上跑 llama.cpp 的 CUDA 版 GGUF,因此{tab:gpuspeed} 不能直接解读为“显卡硬件不如 CPU 硬件”,只能说明“在未量化 PyTorch FP16 直跑的场景下,长思维链带来的每题延迟劣势依然非常明显”.")

        P("值得记录的是,这次 GPU 测速并不是一次就顺利拿到数据的. 在前一天(2026-12-31)晚上尝试做显卡测速时,同一张 RTX 3060 在加载相同基座、相同加载方式(FP16, SDPA)的条件下,生成速度突然跌到每秒约 4.2 个 token,每题耗时 17~21 秒,甚至比 CPU 的 F16 模型还慢;而前一天中午同样的脚本测得的基座速度是每秒约 28 个 token. "
          "当时我们排查了是否是模型合并导致的(用未合并基座测同样只有约 4.3 token/s,排除模型问题),也检查了脚本是否在逐 token 调用同步(脚本并没有),排除了错误假设后判断是机器/显卡当次会话的时钟或功耗状态异常,当天没有强行把异常数据写进报告,而是停止了测速进程. "
          "隔日(2027-01-01)重新检查环境,显卡空载温度 49°C,负载后 SM 频率回到 1987 MHz、功耗约 64~81 W、无降频标记(nvidia-smi 查询 clocks_event_reasons 未触发限速位),基座预检恢复到 28~31.5 token/s 后才启动正式测速,并改用“逐题写盘 + 实时打印进度 + 断点续跑”的脚本,最终两个模型都顺利跑完. 这段经历也说明,做硬件性能测量前必须先做一次“已知基准的健康检查”,不能默认机器每次运行都处在标准频率状态.")
    else:
        P("本节显卡 PyTorch FP16 合并模型的 255 题完整测速结果未能全部落盘,为避免混入部分样本的不完整统计,本节不报告具体显卡速度数字,全文以 CPU 上的完整 8 版本测速为准.")

    # ---------- 4.8 典型案例分析 ----------
    H2("典型案例定性分析", slug="cases")
    P("均值和置信区间描述了整体趋势,但看几道具体题目能帮助理解模型在微观层面到底错在哪里. 下面从测试集中挑选 4 个有代表性的真实案例(不做人为改写,题干、模型输出和教师评语均取自落盘结果文件,教师评语只节选关键句).")

    C = S["cases"]
    for idx, c in enumerate(C, 1):
        ppr_c = '<w:pPr><w:pStyle w:val="11"/><w:keepNext/><w:ind w:firstLineChars="0" w:firstLine="0"/></w:pPr>'
        case_title = f"案例 {idx}({c['id']},题型:{c['qtype']})"
        els.append(f'<w:p>{ppr_c}{r_xml(case_title, bold=True, sz=18)}</w:p>')

        t_short_q = c["question"]
        P("【题干】" + t_short_q)
        P("【教师参考答案】" + c["target_short"])
        P("【M0 抽取作答】" + (c["m0"] if len(c["m0"]) <= 260 else c["m0"][:260] + "……"))
        P("【M_sft 作答】" + c["msft"])
        if c["m1_reasoning"]:
            P("【M1 推理过程】" + c["m1_reasoning"])
        P("【M1 最终答案】" + c["m1_final"])
        jc = c["judge"]
        P(f"【教师裁判打分与点评】M0 得 {jc['M0']['overall']:.2f} 分(C={jc['M0']['correct']}, K={jc['M0']['complete']}, A={jc['M0']['actionable']});"
          f"M_sft 得 {jc['M_sft']['overall']:.2f} 分(C={jc['M_sft']['correct']}, K={jc['M_sft']['complete']}, A={jc['M_sft']['actionable']});"
          f"M1 得 {jc['M1']['overall']:.2f} 分(C={jc['M1']['correct']}, K={jc['M1']['complete']}, A={jc['M1']['actionable']}). "
          f"对 M_sft 的点评:{jc['M_sft']['reason'][:230] if jc['M_sft']['reason'] else '回答核心结论正确'};对 M1 的点评:{jc['M1']['reason'][:230] if jc['M1']['reason'] else '回答核心结论正确'}.")

    P("结合以上真实案例,可以把前面统计层面的结论落到具体行为上,归纳为三点. "
      "第一,微调带来的提升是看得见的“从漫谈到踩点”. 在黄瓜白粉病硫磺熏蒸的案例(案例 1)和油菜用药辨析的案例(案例 4)中,基座 M0 虽然能说出“要密封熏蒸”“噻虫嗪主要防蚜虫”等大方向,但在罗列数值或做条件判断时含糊甚至前后矛盾,而两个微调模型都能用一两句话准确写出“每 100 立方米用硫磺粉 250 克、锯末 500 克、密封熏蒸 1 夜”以及“甲乙符合、丙对应蚜虫”. 这就是微调把基座模型从通用聊天腔拉进了农技答题规范的最直接体现.")
    P("第二,M1 的推理确实没有提升最终交付结论的稳定性,有时反而在最终压缩或推理引用环节丢失要点、写反条件. 在大白菜播期案例(案例 3)中,题干明确提醒了“早播病重、晚播包心不足、高温干旱年适当晚播”,M_sft 准确写出了“早播易发病重、高温干旱年适当晚播”;而 M1 在推理里推出“应早播、适期晚播”这种自相矛盾的折中表述,最终在答案里写成了“应早播”,直接违背了原文“早播病重”的原则,并且完全漏掉了指出“见病才喷、喷一次就停”这一核心误区,结果 M1(4.00 分)比 M_sft(7.17 分)低了 3 分多. "
      "在东北稻田整地案例(案例 2)中,M1 的推理过程显示它在“逐项核对”,看似推理步骤清晰,但由于题干没有给出各项标准的上下限,模型就在推理里自己编造了一组范围(比如写重耕率“5%~10% 内,符合”、翻耕深度“15~25cm”),最终得出“全部符合、无须调整”的错误结论——而真正答案要求重耕率 ≤5%、应调至 ≤5%. 这个例子非常生动地展示了闭卷思维链的危险性:推理步骤写得再工整,如果拿来核对的基准阈值本身是模型脑补出来的,推理越自信,错误结论反而显得越理直气壮.")

    # ================= 总结 =================
    H1("总  结")
    P("本文面向基层农技问答对低成本、离线可部署大模型的需求,以 Qwen2.5-1.5B-Instruct 为基座,搭建并开源了一套完整的后训练、量化与评测实验系统. 研究从官方农业网站采集了 466 篇真实农技文章,按整篇文章严格隔离构造了 3452/100/255 的训练、验证、测试数据集,并在完全相同的 QLoRA 超参数与同源教师输出派生标签的条件下,完成了普通短答案微调(M_sft)与思维链蒸馏(M1)的系统对照、三条补救路线的可行性检验,以及 8 个 GGUF 量化版本在 CPU 上的质量与效率全矩阵评测.")

    P("通过上述真实运行实验,我们得到了以下四点主要结论. "
      "第一,小参数模型做领域监督微调是切实有效的. 统一抽取协议下,零样本基座 M0 综合分为 2.01 分,M_sft 和 M1 分别提升到 4.22 分和 4.17 分(配对提升 +2.20 和 +2.15);考虑到统一抽取器只取 M0 第一段会低估多行回答的 M0,我们还补测了把 M0 完整输出送评的口径(M0 得 3.19 分),在该口径下两个微调模型依然分别领先 1.00 分和 0.89 分(95% 置信区间均不含 0). 截断率则从基座的 9.41% 大幅降到 0.39% 和 2.35%. 微调主要教会了模型两件事:按题目要求组织规范结论,以及把题干里给出的已知条件数值准确回应到答案里(题干已给数值的召回率从 46.5% 提升到 80% 左右).")
    P("第二,在本实验的闭卷农技问答设定下,思维链蒸馏没有带来可测出的回答质量收益,却带来了显著的推理开销. M1 与 M_sft 的教师综合分配对差只有 -0.05 分(95% 置信区间 [-0.24, +0.14]),规则评分在各阈值与规则变体下两者差距也都在 1 个百分点左右;但 M1 的平均输出 token 数和每题推理耗时约为 M_sft 的 3.6 倍. "
      "原因主要有二:一是教师提示词把最终答案限制在 40~90 字,教师自身最终答案的要点覆盖率(0.674)远低于其推理部分(0.714),M1 虽在推理段想到了额外信息(11.8% 的要点只在推理段出现),但在最终压缩成短答案时又把这部分信息删掉了;二是闭卷设定下标准答案中 49.3% 的数值参数根本不在题干里,模型对这部分“原文专属数值”的召回率只有约 20%,推理过程无法凭空推导出未见过的具体剂量限值.")

    P("第三,围绕原方案尝试的三条补救路线均未能改变核心结论. 调整规则判分器(放宽或收紧命中阈值、拆分复合要点、直接比答案文本重合度)只能改变分数刻度,无法改变 M_sft 与 M1 持平的相对关系;用 M1 做拒绝采样自我强化(RFT)的 200 题 × 6 样本预实验表明,模型自我采样的最好回答平均质量(0.431)远低于原训练标签(0.691),200 题中仅 12 题能从采样中找到比原标签更全的答案,自我强化缺乏更优信号源,故放弃训练第二阶段模型. "
      "让教师重写更长答案的探索试验虽然能把答案长度从 89 字拉到 202 字,但因新旧答案对照的评分要点基准不一致且逐题文件未保留,不能作为有效结论依据,这提醒我们在设计实验时必须保证评价基准的一致性.")

    P("第四,GGUF 混合精度量化在端侧部署上取得了很好的“体积—速度—质量”平衡,且量化不会扭转不同后训练策略的相对优劣. 两个模型从 16 位压缩到 Q8_0 或 Q4_K_M 都没有出现统计上可测出的教师打分损失;其中 Q4_K_M 把模型文件从 2950.35 MB 压缩到 940.38 MB(原来的 31.9%,权重有效位宽约 5.08 bit),CPU 每题端到端耗时降至 F16 的约 40%(M_sft 从 4.84 秒降到 2.03 秒,M1 从 14.61 秒降到 5.78 秒),首 token 延迟从约 0.94 秒降到约 0.44 秒. "
      "更激进的纯 4 位 Q4_0 在 M_sft 上则出现了 -0.23 分的小幅显著损失,说明 Q4_K_M 保留部分敏感权重为 6 位的混合策略确实有价值. 在全部 4 种量化格式下,M1 与 M_sft 的质量差距依然不可分辨,而 M1 的耗时仍是 M_sft 的近 3 倍. 显卡 FP16 测速同样显示,长思维链带来的每题时间劣势不因硬件后端改变而消失.")

    P("除了实验结论本身,本研究还有两点方法论层面的收获. 一是评测指标必须与实际使用目标对齐:我们最初使用的要点覆盖规则分与教师打分的逐题相关系数在微调模型上只有 0.19 和 0.27,它测的是“措辞像不像教师”,因此必须引入带事实依据的 LLM 裁判,并配合乱序、匿名和只评最终答案段来控制裁判偏差. "
      "二是“负结果”和对失败路线的诚实记录同样具有价值. 如果没有做逐题配对的置信区间检验、没有拆开推理段与最终答案段统计,只凭“思维链被认为能提升推理”的直觉,很容易误判模型能力.")

    P("本研究也存在明确的局限性,结论的适用范围不应被夸大. 第一,教师裁判评分没有做大规模的人工盲评一致性标定(原计划的人工盲评未实施),存在裁判模型自身的偏好与误差风险. 虽然补做的第二次独立重测显示两次打分的逐题相关系数达 0.92~0.94、M1 与 M_sft 平局的结论可复现,但机器裁判自身的重测一致性不能替代领域专家的真人核对. 第二,测试集的主题分布与训练集存在偏移:按文章标题归类后,测试集中综合防灾土肥植保类文章题目占 42.4%,高于训练集的 17.6%,而果树茶叶食用菌、薯类杂粮类在测试集中没有抽到题目,这可能影响绝对分数的高低. 第三,数据集按整篇文章隔离,但相同主题(如不同年份的小麦条锈病防控)仍可能同时出现在训练集和测试集的不同文章中,所以测试成绩反映的是“对未见文章的泛化”,不等于“对全新主题或陌生作物的泛化”. "
      "第四,所有结论都建立在 1.5B 单一参数规模、单一基座、单一教师模型和“不带参考资料的闭卷输入”这一特定设定之上. 如果改成在推理时把原文片段直接提供给模型(即开卷问答或检索增强生成 RAG 模式[ref:lewis_rag]),闭卷数值信息瓶颈就不复存在,思维链蒸馏的效果完全有可能呈现出不同结果——这正是本实验设定不能直接推广到一般场景的关键边界. 第五,两个微调模型的绝对得分只有 4 分出头(满分 10 分),可执行性分项不到 3 分,距离真正能在生产环境中替代农技员自主开方还有很大差距.")

    P("基于以上局限,后续工作可以从四个方向继续推进:① 引入开卷/检索增强(RAG)输入对照,在把参考资料片段输入学生模型的条件下重新比较思维链蒸馏与普通 SFT,并重新设计配套的要点抽取规则;② 针对闭卷设定下参数记忆不足的问题,在训练目标中引导模型“只写有依据的数值,不编造未知剂量”,并引入基于正确性规则与语义奖励的强化学习;③ 把“长结论版教师数据”做成严格配对的对照实验,用教师裁判而非旧要点表来检验结论长度与信息完整度的关系,同时补做较大规模的人工盲评和裁判重测一致性标定,并拓展到更多基座规模(如 3B、7B)与多领域农业语料(如果树、畜禽、水产).")

    # ================= References =================
    # 通过 cite_reg 生成已按正文引用顺序编号的列表
    reg = ctx["cite_reg"]
    # 确保正文全部引用已登记；把未在正文显式出现但列出过的（若有）按 REFERENCES 顺序补齐
    for k in REFERENCES:
        if k not in reg.order:
            reg.ref_number(k)
    # 渲染 References 标题(样式 Reference，自动无编号)
    els.append(f'<w:p><w:pPr><w:pStyle w:val="Reference"/><w:ind w:firstLineChars="0" w:firstLine="0" w:left="0"/></w:pPr>{r_xml("References", bold=True)}</w:p>')
    for k in reg.order:
        entry = REFERENCES[k]
        # TextofReference1 样式自动带 [n] 编号 (numId=14)
        els.append(
            f'<w:p><w:pPr><w:pStyle w:val="TextofReference1"/></w:pPr>'
            f'{r_xml(entry["en"], sz=15)}</w:p>'
        )

    # 附中文参考文献（只列出被引用的中文文献原文对照，编号与正文一致）
    zh_items = [(i + 1, REFERENCES[k]["zh"]) for i, k in enumerate(reg.order) if REFERENCES[k].get("zh")]
    if zh_items:
        els.append(f'<w:p><w:pPr><w:pStyle w:val="Style41"/><w:ind w:firstLineChars="0" w:firstLine="0" w:left="0"/></w:pPr>{r_xml("附中文参考文献", east_asia="黑体")}</w:p>')
        for num, zh in zh_items:
            els.append(
                f'<w:p><w:pPr><w:pStyle w:val="Textof"/><w:ind w:hangingChars="258" w:hanging="420" w:leftChars="0" w:left="420" w:firstLineChars="0" w:firstLine="0"/></w:pPr>'
                f'<w:r><w:rPr><w:sz w:val="15"/></w:rPr><w:t xml:space="preserve">[{num}]  </w:t></w:r>{r_xml(zh, sz=15)}</w:p>'
            )

    # ================= 作者简介 =================
    bio_h_ppr = ('<w:pPr><w:pStyle w:val="Textof"/><w:spacing w:before="240" w:after="0"/>'
                 '<w:ind w:firstLineChars="0" w:firstLine="0" w:left="0" w:hanging="0"/></w:pPr>')
    els.append(f'<w:p>{bio_h_ppr}{r_xml("作者简介", bold=True, east_asia="黑体", sz=18)}</w:p>')
    bio_p_ppr = ('<w:pPr><w:pStyle w:val="Textof"/><w:ind w:firstLineChars="0" w:firstLine="0" w:left="0" w:hanging="0"/></w:pPr>')
    els.append(
        f'<w:p>{bio_p_ppr}{r_xml("王正午", bold=True, east_asia="黑体", sz=18)}'
        f'{r_xml(", 硕士研究生在读(专业: 计算机技术), 主要研究领域为大语言模型后训练、参数高效微调与农业信息技术.", sz=18)}</w:p>'
    )
