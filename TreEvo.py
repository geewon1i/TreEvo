from typing import Optional, List
import logging
import subprocess
import numpy as np
import pandas as pd
import os
import uuid
import wandb
from datetime import datetime
from omegaconf import DictConfig
import json
import re

from utils.utils import *
from utils.llm_client.base import BaseClient


def safe_for_logging(text: str) -> str:
    try:
        return text.encode("ascii", "ignore").decode("ascii")
    except Exception:
        return text


class TreEvo:
    def __init__(
        self,
        cfg: DictConfig,
        root_dir: str,
        generator_llm: BaseClient,
        code_llm: Optional[BaseClient] = None,
        reflector_llm: Optional[BaseClient] = None,

        short_reflector_llm: Optional[BaseClient] = None,
        long_reflector_llm: Optional[BaseClient] = None,
        crossover_llm: Optional[BaseClient] = None,
        mutation_llm: Optional[BaseClient] = None
    ) -> None:
        self.cfg = cfg
        self.generator_llm = generator_llm
        self.code_llm = code_llm or generator_llm
        self.reflector_llm = reflector_llm or generator_llm

        self.short_reflector_llm = short_reflector_llm or self.reflector_llm
        self.long_reflector_llm = long_reflector_llm or self.reflector_llm
        self.crossover_llm = crossover_llm or generator_llm
        self.mutation_llm = mutation_llm or generator_llm

        self.root_dir = root_dir

        self.mutation_rate = cfg.mutation_rate
        self.pruning_rate = cfg.pruning_rate
        self.iteration = 0
        self.function_evals = 0
        self.elitist = None
        self.long_term_reflection_str = ""
        self.best_obj_overall = None
        self.best_code_overall = None
        self.best_code_path_overall = None

        self.best_test_obj = 0
        self.wandb_log = 0
        self.object_n = cfg.object_n

        self.wandb = wandb.init(
            project='TreEvo',
            name=f'{self.cfg.problem.problem_name}_{self.cfg.algorithm}_{datetime.now().strftime("%Y%m%d_%H%M%S")}',
            config={
                'algo': self.cfg.algorithm,
                'evaluations': self.cfg.max_fe,
                'llm_client': self.cfg.llm_client,
                'pop_size': self.cfg.pop_size,
                'object_n': self.cfg.object_n,
            },
            tags=[self.cfg.problem.problem_name, self.cfg.algorithm],
        )

        self.init_prompt()
        self.init_population()

    # Prompt 初始化

    def init_prompt(self) -> None:
        self.problem = self.cfg.problem.problem_name
        self.problem_desc = self.cfg.problem.description
        self.problem_size = self.cfg.problem.problem_size
        self.func_name = self.cfg.problem.func_name
        self.obj_type = self.cfg.problem.obj_type
        self.problem_type = self.cfg.problem.problem_type

        logging.info("Problem: " + self.problem)
        logging.info("Problem description: " + self.problem_desc)
        logging.info("Function name: " + self.func_name)

        self.prompt_dir = f"{self.root_dir}/prompts"
        self.output_dir = f"{self.root_dir}/problems/{self.problem}/tmp"
        os.makedirs(self.output_dir, exist_ok=True)

        # 问题相关 prompts
        prompt_path_suffix = "_black_box" if self.problem_type == "black_box" else ""
        problem_prompt_path = f'{self.prompt_dir}/{self.problem}{prompt_path_suffix}'
        self.func_signature = file_to_string(f'{problem_prompt_path}/func_signature.txt')
        self.func_desc = file_to_string(f'{problem_prompt_path}/func_desc.txt')
        self.seed_tree = file_to_string(f'{problem_prompt_path}/seed_tree.txt')
        self.tree_desc = file_to_string(f'{problem_prompt_path}/tree_desc.txt')

        if os.path.exists(f'{problem_prompt_path}/external_knowledge.txt'):
            self.external_knowledge = file_to_string(f'{problem_prompt_path}/external_knowledge.txt')
            # 外部知识作为长期反思的初始内容
            self.long_term_reflection_str = self.external_knowledge
        else:
            self.external_knowledge = ""

        # 通用 prompts（生成 / 交叉 / 变异 / 剪枝 / 代码生成）
        self.system_generator_prompt = file_to_string(f'{self.prompt_dir}/commonO/system_generator.txt')
        self.crossover_prompt = file_to_string(f'{self.prompt_dir}/commonO/crossover.txt')
        self.mutation_prompt = file_to_string(f'{self.prompt_dir}/commonO/mutation.txt')
        self.pruning_prompt = file_to_string(f'{self.prompt_dir}/commonO/pruning.txt')
        self.system_code_generator_prompt = file_to_string(
            f'{self.prompt_dir}/commonO/system_code_generator.txt'
        ).format(
            func_name=self.func_name
        )
        self.user_generator_prompt = file_to_string(f'{self.prompt_dir}/commonO/user_generator.txt').format(
            problem_desc=self.problem_desc,
            tree_desc=self.tree_desc,
        )
        self.seed_prompt = file_to_string(f'{self.prompt_dir}/commonO/seed.txt').format(
            seed_tree=self.seed_tree
        )

        # 反思相关 prompts
        self.system_reflector_prompt = file_to_string(f'{self.prompt_dir}/commonO/system_reflector.txt')
        self.user_reflector_st_prompt = file_to_string(f'{self.prompt_dir}/commonO/user_reflector_st.txt')
        self.user_reflector_lt_prompt = file_to_string(f'{self.prompt_dir}/commonO/user_reflector_lt.txt')

        # 只打印一次大 prompt
        self.print_crossover_prompt = False
        self.print_mutate_prompt = False
        self.print_pruning_prompt = False
        self.print_short_term_reflection_prompt = True
        self.print_long_term_reflection_prompt = True

    # ===================== 初始种群 =====================

    def init_population(self) -> None:
        """
        初始化：
        - 先用 seed_tree 生成 seed 代码并评估，作为 baseline；
        - 再生成初代 tree population，翻译成 code，评估。
        """
        # ---------- seed tree ----------
        seed_ind_tree = {
            "tree_path": f"problem_iter{self.iteration}_tree0.txt",
            "tree": self.seed_tree,
            "response_id": 0,
        }
        self.seed_ind_tree = seed_ind_tree

        # ---------- seed 代码 ----------
        logging.info("Generating seed function...")
        system = self.system_code_generator_prompt + "\n" + self.func_desc
        user = self.seed_tree
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        logging.info(safe_for_logging(
            "Seed Code Prompt: \nSystem Prompt: \n" + system + "\nUser Prompt: \n" + user
        ))

        responses = self.generator_llm.multi_chat_completion([messages])
        population = [self.response_to_individual(response, response_id)
                      for response_id, response in enumerate(responses)]

        logging.info("Evaluating seed function...")
        code = population[0]["code"]
        logging.info("Seed function code: \n" + safe_for_logging(code))
        seed_ind = {
            "stdout_filepath": f"problem_iter{self.iteration}_stdout0.txt",
            "code_path": f"problem_iter{self.iteration}_code0.py",
            "code": code,
            "response_id": 0,
        }
        self.seed_ind = seed_ind
        # 合并 tree + code
        self.seed_ind = merge_lists_by_response_id([self.seed_ind], [self.seed_ind_tree])[0]
        self.population = self.evaluate_population([self.seed_ind])

        if not self.seed_ind["exec_success"]:
            raise RuntimeError(f"Seed function is invalid. Please check the stdout file in {os.getcwd()}.")

        self.update_iter()

        # ---------- 初代 tree population ----------
        system = self.system_generator_prompt
        user = self.user_generator_prompt + "\n" + self.seed_prompt + "\n" + self.long_term_reflection_str
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        logging.info(safe_for_logging(
            "Initial Population Tree Prompt: \nSystem Prompt: \n" + system + "\nUser Prompt: \n" + user
        ))

        responses = self.generator_llm.multi_chat_completion(
            [messages],
            self.cfg.init_pop_size,
            temperature=self.generator_llm.temperature + 0.3
        )
        population_tree = [self.response_to_tree(response, response_id)
                           for response_id, response in enumerate(responses)]

        # tree -> code
        messages_lst = self.gen_code_prompt(population_tree)
        logging.info("Initial Population Code Prompt: \nSystem Prompt: \n"
                     + safe_for_logging(self.system_code_generator_prompt)
                     + "\n(User prompts omitted for brevity)")

        responses = self.generator_llm.multi_chat_completion(messages_lst)
        population = [self.response_to_individual(response, response_id)
                      for response_id, response in enumerate(responses)]

        population = merge_lists_by_response_id(population, population_tree)

        population = self.evaluate_population(population)
        self.population = population
        self.update_iter()

    # ===================== response 解析 =====================

    def response_to_tree(self, response: str, response_id: int, file_name: str = None) -> dict:
        file_name = f"problem_iter{self.iteration}_tree{response_id}.txt" if file_name is None else file_name + ".txt"
        with open(file_name, 'w', encoding="utf-8") as file:
            file.writelines(response + '\n')

        tree = extract_tree_from_generator(response)

        individual = {
            "tree_path": file_name,
            "tree": tree,
            "response_id": response_id,
        }
        return individual

    def response_to_individual(self, response: str, response_id: int, file_name: str = None) -> dict:
        file_name = f"problem_iter{self.iteration}_response{response_id}.txt" if file_name is None else file_name + ".txt"
        with open(file_name, 'w', encoding="utf-8") as file:
            file.writelines(response + '\n')

        code = extract_code_from_generator(response)

        std_out_filepath = f"problem_iter{self.iteration}_stdout{response_id}.txt" if file_name is None else file_name.replace("response", "stdout")

        individual = {
            "stdout_filepath": std_out_filepath,
            "code_path": f"problem_iter{self.iteration}_code{response_id}.py",
            "code": code,
            "response_id": response_id,
        }
        return individual

    # ===================== 评估相关 =====================

    def mark_invalid_individual(self, individual: dict, traceback_msg: str) -> dict:
        individual["exec_success"] = False
        individual["obj"] = float("inf")
        individual["traceback_msg"] = traceback_msg
        return individual

    def _compute_diversity_scores(self, population: list[dict]) -> None:
        """
        基于 signal 向量，给每个成功个体一个 [0,1] 的多样性分：
        diversity_i = 1 - mean_j |corr(signal_i, signal_j)| (j != i)
        """
        valid_inds = [
            ind for ind in population
            if ind.get("exec_success") and "metrics" in ind and ind["metrics"].get("signal_path")
        ]
        if len(valid_inds) < 2:
            for ind in valid_inds:
                ind["metrics"]["diversity"] = 0.5
            return

        signals = []
        keep_inds = []
        for ind in valid_inds:
            sig_path = ind["metrics"].get("signal_path")
            try:
                sig = np.load(sig_path).astype(float).ravel()
                if np.all(~np.isfinite(sig)):
                    continue
                signals.append(sig)
                keep_inds.append(ind)
            except Exception as e:
                logging.info(f"Failed to load signal from {sig_path}: {e}")

        if len(signals) < 2:
            for ind in keep_inds:
                ind["metrics"]["diversity"] = 0.5
            return

        signals = np.stack(signals, axis=0)
        col_std = signals.std(axis=0)
        mask = col_std > 1e-12
        if mask.sum() < 2:
            for ind in keep_inds:
                ind["metrics"]["diversity"] = 0.5
            return
        signals = signals[:, mask]

        corr = np.corrcoef(signals)
        M = corr.shape[0]

        for i, ind in enumerate(keep_inds):
            row = corr[i]
            mean_abs_corr = (np.sum(np.abs(row)) - 1.0) / max(M - 1, 1)
            diversity = 1.0 - mean_abs_corr
            diversity = float(max(0.0, min(1.0, diversity)))
            ind["metrics"]["diversity"] = diversity

    def _compute_logic_scores(self, population: list[dict]) -> None:
        candidates = [
            ind for ind in population
            if ind.get("exec_success")
            and "tree" in ind
            and "metrics" in ind
            and ind["metrics"].get("logic") is None
        ]
        if not candidates:
            return

        messages_lst = []
        for ind in candidates:
            factor_expr = ind["tree"]
            system = (
                "You are a senior quantitative researcher in finance.\n"
                "Your task is to judge whether a formula factor (written in qlib-style syntax) "
                "is economically reasonable and consistent with financial logic.\n"
                "Return ONLY one number between 50 and 100 (inclusive), where higher is better."
            )
            user = (
                "Please score the following factor expression based on financial rationality, robustness, "
                "and interpretability. Consider whether it makes sense economically, avoids obvious look-ahead "
                "bias or data leakage, and whether the construction is meaningful.\n\n"
                f"Factor:\n{factor_expr}\n\n"
                "Return ONLY a single number between 50 and 100. No explanation, no extra text."
            )
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
            messages_lst.append(messages)

        try:
            responses = self.generator_llm.multi_chat_completion(messages_lst)
        except Exception as e:
            logging.info(f"Error when querying LLM for logic scores: {e}")
            for ind in candidates:
                ind["metrics"]["logic"] = 75.0
            return

        num_pattern = re.compile(r"[-+]?\d*\.?\d+")
        for ind, resp in zip(candidates, responses):
            score = 75.0
            try:
                if isinstance(resp, str):
                    text = resp
                else:
                    text = resp.get("content", "") if isinstance(resp, dict) else str(resp)

                m = num_pattern.search(text)
                if m:
                    score = float(m.group())
                score = max(50.0, min(100.0, score))
            except Exception as e:
                logging.info(f"Failed to parse logic score from '{resp}': {e}")
                score = 75.0
            ind["metrics"]["logic"] = score

    def _aggregate_alphaeval_score(self, population: list[dict]) -> None:
        default_weights = {
            "pps": 0.4,
            "rre": 0.2,
            "pfs": 0.2,
            "logic": 0.1,
            "diversity": 0.1,
        }
        if hasattr(self.cfg, "alphaeval") and "weights" in self.cfg.alphaeval:
            wcfg = self.cfg.alphaeval.weights
            weights = {
                "pps": float(wcfg.get("pps", default_weights["pps"])),
                "rre": float(wcfg.get("rre", default_weights["rre"])),
                "pfs": float(wcfg.get("pfs", default_weights["pfs"])),
                "logic": float(wcfg.get("logic", default_weights["logic"])),
                "diversity": float(wcfg.get("diversity", default_weights["diversity"])),
            }
        else:
            weights = default_weights

        valid_inds = [
            ind for ind in population
            if ind.get("exec_success") and "metrics" in ind
        ]
        if not valid_inds:
            return

        def collect(name, default=0.0):
            arr = []
            for ind in valid_inds:
                v = ind["metrics"].get(name)
                if v is None or not np.isfinite(v):
                    v = default
                arr.append(float(v))
            return np.array(arr, dtype=float)

        pps_arr = collect("pps", 0.0)
        rre_arr = collect("rre", 0.0)
        pfs_arr = collect("pfs", 0.0)
        logic_arr = collect("logic", 75.0) 
        div_arr = collect("diversity", 0.5)

        eps = 1e-8

        def minmax(x):
            x_min = float(np.min(x))
            x_max = float(np.max(x))
            if x_max - x_min < eps:
                return np.zeros_like(x)
            return (x - x_min) / (x_max - x_min + eps)


        pps_norm = minmax(pps_arr)
        rre_norm = np.clip(rre_arr, 0.0, 1.0)
        pfs_norm = np.clip(pfs_arr, -1.0, 1.0)
        pfs_norm = (pfs_norm + 1.0) / 2.0

        div_norm = np.clip(div_arr, 0.0, 1.0)


        logic_norm = (logic_arr - 50.0) / 50.0
        logic_norm = np.clip(logic_norm, 0.0, 1.0)

        for i, ind in enumerate(valid_inds):
            score = (
                weights["pps"]       * float(pps_norm[i]) +
                weights["rre"]       * float(rre_norm[i]) +
                weights["pfs"]       * float(pfs_norm[i]) +
                weights["logic"]     * float(logic_norm[i]) +
                weights["diversity"] * float(div_norm[i])
            )
            ind["alphaeval_score"] = float(score)
            ind["obj"] = -float(score)
    def evaluate_population(self, population: list[dict]) -> list[dict]:
        inner_runs = []
        # ---------- 第一步：启动所有 eval 进程 ----------
        for response_id in range(len(population)):
            self.function_evals += 1
            if population[response_id]["code"] is None:
                population[response_id] = self.mark_invalid_individual(population[response_id], "Invalid response!")
                inner_runs.append(None)
                continue

            logging.info(f"Iteration {self.iteration}: Running Code {response_id}")

            try:
                process = self._run_code(population[response_id], response_id)
                inner_runs.append(process)
            except Exception as e:
                logging.info(f"Error for response_id {response_id}: {e}")
                population[response_id] = self.mark_invalid_individual(population[response_id], str(e))
                inner_runs.append(None)

        # ---------- 第二步：读取 stdout，优先解析 JSON metrics ----------
        for response_id, inner_run in enumerate(inner_runs):
            if inner_run is None:
                continue
            try:
                inner_run.communicate(timeout=self.cfg.timeout)
            except subprocess.TimeoutExpired as e:
                logging.info(f"Error for response_id {response_id}: {e}")
                population[response_id] = self.mark_invalid_individual(population[response_id], str(e))
                inner_run.kill()
                continue

            individual = population[response_id]
            stdout_filepath = individual["stdout_filepath"]
            with open(stdout_filepath, 'r', encoding="utf-8") as f:
                stdout_str = f.read()
            traceback_msg = filter_traceback(stdout_str)

            if traceback_msg != '':
                population[response_id] = self.mark_invalid_individual(population[response_id], traceback_msg)
                logging.info(
                    f"Iteration {self.iteration}, response_id {response_id}: Invalid (traceback)."
                )
                continue

            # 没有 traceback，尝试解析 JSON
            lines = [l for l in stdout_str.strip().split('\n') if l.strip() != ""]
            metrics = None
            if lines:
                last_line = lines[-1]
                try:
                    metrics = json.loads(last_line)
                except Exception:
                    metrics = None

            if metrics is not None and isinstance(metrics, dict) and "pps" in metrics:
                individual["metrics"] = metrics
                try:
                    ic_val = float(metrics.get("ic", 0.0))
                except Exception:
                    ic_val = 0.0
                individual["base_obj"] = abs(ic_val)
                individual["exec_success"] = True
                logging.info(
                    f"Iteration {self.iteration}, response_id {response_id}: "
                    f"Parsed metrics from JSON (ic={ic_val:.6f}, pps={metrics.get('pps', 0.0):.6f})."
                )
            else:
                try:
                    val = float(lines[-2])
                    individual["obj"] = val if self.obj_type == "min" else -val
                    individual["exec_success"] = True
                    logging.info(
                        f"Iteration {self.iteration}, response_id {response_id}: "
                        f"Fallback objective value from stdout: {individual['obj']}"
                    )
                except Exception:
                    population[response_id] = self.mark_invalid_individual(
                        population[response_id],
                        "Invalid std out / objective value and no valid JSON metrics!"
                    )
                    logging.info(
                        f"Iteration {self.iteration}, response_id {response_id}: "
                        f"Invalid stdout, mark as invalid."
                    )

        # ---------- 第三步：对有 metrics 的个体做 AlphaEval 后处理 ----------
        #self._compute_diversity_scores(population)
        #self._compute_logic_scores(population)
        #self._aggregate_alphaeval_score(population)

        # ---------- 第四步：日志 ----------
        for response_id, ind in enumerate(population):
            if ind.get("exec_success"):
                obj_val = ind.get("obj", None)
                alphaeval = ind.get("alphaeval_score", None)
                if alphaeval is not None:
                    logging.info(
                        f"Iteration {self.iteration}, response_id {response_id}: "
                        f"AlphaEval score={alphaeval:.6f}, obj={obj_val}"
                    )
                else:
                    logging.info(
                        f"Iteration {self.iteration}, response_id {response_id}: "
                        f"Objective value={obj_val}"
                    )
        return population


    def _run_code(self, individual: dict, response_id: int) -> subprocess.Popen:
        logging.debug(f"Iteration {self.iteration}: Processing Code Run {response_id}")

        unique_filename = f"gpt_temp_{response_id}_{uuid.uuid4().hex[:8]}.py"
        output_path = os.path.join(self.output_dir, unique_filename)

        with open(output_path, 'w', encoding="utf-8") as file:
            file.writelines(individual["code"] + '\n')

        eval_file_path = f'{self.root_dir}/problems/{self.problem}/eval.py' \
            if self.problem_type != "black_box" \
            else f'{self.root_dir}/problems/{self.problem}/eval_black_box.py'

        with open(individual["stdout_filepath"], 'w') as f:
            process = subprocess.Popen(
                ['python', '-u', eval_file_path, f'{self.problem_size}', self.root_dir, "train", output_path,
                 f'{self.object_n}'],
                stdout=f,
                stderr=f
            )

        block_until_running(individual["stdout_filepath"], log_status=True,
                            iter_num=self.iteration, response_id=response_id)
        return process

    def test_best_individual(self):
        unique_filename = f"gpt_temp_{uuid.uuid4().hex[:8]}.py"
        output_path = os.path.join(self.output_dir, unique_filename)
        with open(output_path, 'w', encoding="utf-8") as file:
            file.writelines(self.best_code_overall + '\n')
        test_script = f"{self.root_dir}/problems/{self.cfg.problem.problem_name}/eval.py"
        test_script_stdout = "best_code_overall_test_stdout.txt"

        with open(test_script_stdout, 'w', encoding="utf-8") as stdout:
            subprocess.run(
                ["python", test_script, "-1", self.root_dir, "test", output_path, f'{self.object_n}'],
                stdout=stdout
            )
        with open(test_script_stdout, 'r', encoding="utf-8") as f:
            stdout_str = f.read()
            traceback_msg = filter_traceback(stdout_str)

            if traceback_msg == '':
                try:
                    val = float(stdout_str.split('\n')[-2])
                    self.best_test_obj = val if self.obj_type == "min" else -val
                except Exception:
                    pass
            else:
                pass

        self.wandb.log({"best_train_obj": abs(self.best_obj_overall), "best_test_obj": abs(self.best_test_obj)})

    # ===================== 迭代更新 & 选拔 =====================

    def update_iter(self) -> None:
        population = self.population
        objs = [individual["obj"] for individual in population if individual["exec_success"]]
        
        if objs:
            best_obj = min(objs)
            # Find the individual with best_obj
            best_ind = next(ind for ind in population if ind.get("obj") == best_obj)
            
            if self.best_obj_overall is None or best_obj < self.best_obj_overall:
                self.best_obj_overall = best_obj
                self.best_code_overall = best_ind["code"]
                self.best_code_path_overall = best_ind["code_path"]

            if self.elitist is None or best_obj < self.elitist["obj"]:
                self.elitist = best_ind
                logging.info(f"Iteration {self.iteration}: Elitist: {self.elitist['obj']}")

            best_path = self.best_code_path_overall.replace(".py", ".txt").replace("code", "response")
            logging.info(
                f"Best obj: {self.best_obj_overall}, "
                f"Best Code Path: {print_hyperlink(best_path, self.best_code_path_overall)}"
            )
        
        logging.info(f"Iteration {self.iteration} finished...")
        logging.info(f"Function Evals: {self.function_evals}")

        if self.function_evals >= self.wandb_log and self.wandb_log <= self.cfg.max_fe:
            self.test_best_individual()
            self.wandb_log += self.cfg.pop_size

        self.iteration += 1

    def elite_survival(self, candidates: list[dict]) -> list[dict]:
        """
        精英保留机制：对所有候选个体进行排名，选出前 n 个进入下一代。
        """
        success_inds = [ind for ind in candidates if ind.get("exec_success", False)]
        
        sorted_inds = sorted(success_inds, key=lambda x: x["obj"])

        if len(sorted_inds) >= self.cfg.pop_size:
            return sorted_inds[:self.cfg.pop_size]
        else:
            remaining = self.cfg.pop_size - len(sorted_inds)
            failed_inds = [ind for ind in candidates if not ind.get("exec_success", False)]
            return sorted_inds + failed_inds[:remaining]

    def rank_select(self, population: list[dict], n_parents: int = None) -> Optional[list[dict]]:
        """
        Selection for parents (breeding pool).
        Using rank-based probability selection.
        """
        if self.problem_type == "black_box":
            population = [individual for individual in population
                          if individual["exec_success"] and individual["obj"] < self.seed_ind["obj"]]
        else:
            population = [individual for individual in population if individual["exec_success"]]
        
        if len(population) < 2:
            return None

        population = sorted(population, key=lambda x: x["obj"])
        ranks = [i for i in range(len(population))]
        probs = [1 / (rank + 1 + len(population)) for rank in ranks]
        probs = [prob / sum(probs) for prob in probs]
        
        target_size = n_parents if n_parents is not None else 2 * self.cfg.pop_size
        
        selected_population = []
        trial = 0
        while len(selected_population) < target_size:
            trial += 1
            parents = np.random.choice(population, size=2, replace=False, p=probs)
            if parents[0]["obj"] != parents[1]["obj"]:
                selected_population.extend(parents)
            if trial > 1000:
                selected_population.extend(parents)
                
        return selected_population[:target_size]

    def random_select(self, population: list[dict], n_parents: int = None) -> Optional[list[dict]]:
        """
        Random selection for parents.
        """
        selected_population = []
        if self.problem_type == "black_box":
            population = [individual for individual in population
                          if individual["exec_success"] and individual["obj"] < self.seed_ind["obj"]]
        else:
            population = [individual for individual in population if individual["exec_success"]]
        
        if len(population) < 2:
            return None

        target_size = n_parents if n_parents is not None else 2 * self.cfg.pop_size

        trial = 0
        while len(selected_population) < target_size:
            trial += 1
            parents = np.random.choice(population, size=2, replace=False)
            if parents[0]["obj"] != parents[1]["obj"]:
                selected_population.extend(parents)
            if trial > 1000:
                selected_population.extend(parents)
                
        return selected_population[:target_size]

    # ===================== Tree -> Code prompt =====================

    def gen_code_prompt(self, population: list[dict]) -> list[list[dict]]:
        messages_lst = []
        system = self.system_code_generator_prompt + "\n" + self.func_desc
        for individual in population:
            user = individual["tree"] or ""
            logging.info("Generating code for tree:\n" + safe_for_logging(user))
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            messages_lst.append(messages)
        return messages_lst

    # ===================== 短期反思 =====================

    def gen_short_term_reflection_prompt(self, ind1: dict, ind2: dict) -> list[dict]:
        """
        Generates reflection prompt comparing two individuals.
        ind1 and ind2 can be (Parent, Child).
        Logic determines which is better and asks "why".
        """
        if ind1["obj"] == ind2["obj"]:
            better_ind, worse_ind = ind1, ind2
        elif ind1["obj"] < ind2["obj"]:
            better_ind, worse_ind = ind1, ind2
        else:
            better_ind, worse_ind = ind2, ind1

        better_tree = better_ind["tree"]
        worse_tree = worse_ind["tree"]

        system = self.system_reflector_prompt
        user = self.user_reflector_st_prompt.format(
            problem_desc=self.problem_desc,
            tree_desc=self.tree_desc,
            better_tree=better_tree,
            worse_tree=worse_tree,
        )
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]

        if self.print_short_term_reflection_prompt:
            logging.info(safe_for_logging(
                "Short-term Reflection Prompt: \nSystem Prompt:\n"
                + system + "\nUser Prompt:\n" + user
            ))
            self.print_short_term_reflection_prompt = False

        return messages

    def gen_operation_reflections(self, parents: list[dict], children: list[dict], op_type: str) -> list[str]:
        """
        对操作结果进行反思：比较新子代与其父代。
        Crossover: parents列表是 [p1a, p1b, p2a, p2b...]，children是 [c1, c2...]
        Mutation/Pruning: parents列表是 [p1, p2...]，children是 [c1, c2...]
        """
        messages_lst = []
        
        for i, child in enumerate(children):
            if not child.get("exec_success", False):
                continue

            if op_type == "crossover":
                # Child i comes from parents 2*i and 2*i+1
                if 2*i+1 < len(parents):
                    p1 = parents[2*i]
                    p2 = parents[2*i+1]
                    # 比较 child 和 表现较好的 parent (或者你可以修改策略为比较两者)
                    best_parent = p1 if p1.get("obj", float('inf')) < p2.get("obj", float('inf')) else p2
                    if best_parent.get("exec_success", False):
                        messages = self.gen_short_term_reflection_prompt(best_parent, child)
                        messages_lst.append(messages)
            else:
                # Mutation/Pruning: Child i comes from parent i
                if i < len(parents):
                    parent = parents[i]
                    if parent.get("exec_success", False):
                        messages = self.gen_short_term_reflection_prompt(parent, child)
                        messages_lst.append(messages)
            
        if not messages_lst:
            return []
            
        reflections = self.short_reflector_llm.multi_chat_completion(messages_lst)
        return reflections

    # ===================== 长期反思 =====================

    def long_term_reflection(self, short_term_reflections: list[str]) -> None:
        if not short_term_reflections:
            return

        system = self.system_reflector_prompt
        user = self.user_reflector_lt_prompt.format(
            problem_desc=self.problem_desc,
            prior_reflection=self.long_term_reflection_str,
            new_reflection="\n\n".join(short_term_reflections),
        )
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]

        if self.print_long_term_reflection_prompt:
            logging.info(safe_for_logging(
                "Long-term Reflection Prompt: \nSystem Prompt:\n"
                + system + "\nUser Prompt:\n" + user
            ))
            self.print_long_term_reflection_prompt = False

        summary = self.long_reflector_llm.multi_chat_completion([messages])[0]
        # 累积（你也可以改成别的策略）
        self.long_term_reflection_str = summary

        with open(f"problem_iter{self.iteration}_long_term_reflection.txt", "w", encoding="utf-8") as f:
            f.write(self.long_term_reflection_str + "\n")


    def gen_crossover_prompt(self, ind1: dict, ind2: dict) -> list[dict]:
        system = self.system_generator_prompt
        # 使用全局的 long_term_reflection_str
        reflection = self.long_term_reflection_str
        user = self.crossover_prompt.format(
            user_generator=self.user_generator_prompt,
            parent_tree_1=ind1['tree'],
            parent_tree_2=ind2['tree'],
            reflection=reflection,
        )
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]

        if self.print_crossover_prompt:
            logging.info(safe_for_logging(
                "Crossover Prompt: \nSystem Prompt:\n"
                + system + "\nUser Prompt:\n" + user
            ))
            self.print_crossover_prompt = False

        return messages

    def crossover(self, parents: list[dict], start_id: int) -> list[dict]:
        messages_lst = []
        # parents 应该是成对的
        for i in range(0, len(parents), 2):
            if i + 1 < len(parents):
                parent_1 = parents[i]
                parent_2 = parents[i + 1]
                messages_lst.append(self.gen_crossover_prompt(parent_1, parent_2))

        response_lst = self.crossover_llm.multi_chat_completion(messages_lst)
        
        # 确保ID连续
        crossed_population_tree = [self.response_to_tree(response, start_id + response_id)
                                   for response_id, response in enumerate(response_lst)]

        messages_lst = self.gen_code_prompt(crossed_population_tree)
        logging.info("Generating Crossover Population Code ...")

        responses = self.generator_llm.multi_chat_completion(messages_lst)
        crossed_population = [self.response_to_individual(response, start_id + response_id)
                              for response_id, response in enumerate(responses)]

        crossed_population = merge_lists_by_response_id(crossed_population, crossed_population_tree)
        return crossed_population

    # ===================== Mutation =====================

    def mutate(self, parents: list[dict], start_id: int) -> list[dict]:
        messages_lst = []

        for parent_tree in parents:
            system = self.system_generator_prompt
            user = self.mutation_prompt.format(
                user_generator=self.user_generator_prompt,
                parent_tree=parent_tree['tree'],
                reflection=self.long_term_reflection_str + "\n" + self.external_knowledge
            )
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            messages_lst.append(messages)
            if self.print_mutate_prompt:
                logging.info(safe_for_logging(
                    "Mutation Prompt: \nSystem Prompt:\n"
                    + system + "\nUser Prompt:\n" + user
                ))
                self.print_mutate_prompt = False

        responses = self.mutation_llm.multi_chat_completion(messages_lst)
        population_tree = [self.response_to_tree(response, start_id + response_id)
                           for response_id, response in enumerate(responses)]

        messages_lst = self.gen_code_prompt(population_tree)
        logging.info("Generating Mutation Population Code ...")

        responses = self.generator_llm.multi_chat_completion(messages_lst)
        population = [self.response_to_individual(response, start_id + response_id)
                      for response_id, response in enumerate(responses)]

        population = merge_lists_by_response_id(population, population_tree)
        return population

    # ===================== Pruning =====================

    def pruning(self, parents: list[dict], start_id: int) -> list[dict]:
        messages_lst = []

        for parent_tree in parents:
            system = self.system_generator_prompt
            user = self.pruning_prompt.format(
                user_generator=self.user_generator_prompt,
                parent_tree=parent_tree['tree'],
                reflection=self.long_term_reflection_str + "\n" + self.external_knowledge
            )
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            messages_lst.append(messages)
            if self.print_pruning_prompt:
                logging.info(safe_for_logging(
                    "Pruning Prompt: \nSystem Prompt:\n"
                    + system + "\nUser Prompt:\n" + user
                ))
                self.print_pruning_prompt = False

        responses = self.mutation_llm.multi_chat_completion(messages_lst)
        population_tree = [self.response_to_tree(response, start_id + response_id)
                           for response_id, response in enumerate(responses)]

        messages_lst = self.gen_code_prompt(population_tree)
        logging.info("Generating Pruning Population Code ...")

        responses = self.generator_llm.multi_chat_completion(messages_lst)
        population = [self.response_to_individual(response, start_id + response_id)
                      for response_id, response in enumerate(responses)]

        population = merge_lists_by_response_id(population, population_tree)
        return population

    # ===================== 主循环 =====================

    def evolve(self):
        while self.function_evals < self.cfg.max_fe:
            if all([not individual.get("exec_success", False) for individual in self.population]):
                raise RuntimeError(
                    f"All individuals are invalid. Please check the stdout files in {os.getcwd()}."
                )

            # 候选池：包含当前种群（父代）
            all_candidates = list(self.population)
            
            # --- Crossover ---
            # 选择父母进行交叉 (例如生成 pop_size 个新个体，需要 2 * pop_size 个父母)
            parents_crossover = self.random_select(self.population, n_parents=2*self.cfg.pop_size)
            if parents_crossover:
                # 生成新一代 ID 起点
                start_id = 0 
                crossed_population = self.crossover(parents_crossover, start_id)
                crossed_population = self.evaluate_population(crossed_population)
                
                # 对交叉操作进行反思 (Child vs Parents)
                crossover_reflections = self.gen_operation_reflections(parents_crossover, crossed_population, "crossover")
                
                # 加入候选池
                all_candidates.extend(crossed_population)
            else:
                crossover_reflections = []
                crossed_population = []

            # --- Mutation ---
            # 选择父母进行变异
            n_mutation = int(self.cfg.pop_size * self.mutation_rate)
            parents_mutation = self.random_select(self.population, n_parents=n_mutation)
            if parents_mutation:
                start_id = len(crossed_population)
                mutated_population = self.mutate(parents_mutation, start_id)
                mutated_population = self.evaluate_population(mutated_population)
                
                # 对变异操作进行反思
                mutation_reflections = self.gen_operation_reflections(parents_mutation, mutated_population, "mutation")
                
                all_candidates.extend(mutated_population)
            else:
                mutation_reflections = []
                mutated_population = []

            # --- Pruning ---
            n_pruning = int(self.cfg.pop_size * self.pruning_rate)
            parents_pruning = self.random_select(self.population, n_parents=n_pruning)
            if parents_pruning:
                start_id = len(crossed_population) + len(mutated_population)
                pruned_population = self.pruning(parents_pruning, start_id)
                pruned_population = self.evaluate_population(pruned_population)
                
                # 对剪枝操作进行反思
                pruning_reflections = self.gen_operation_reflections(parents_pruning, pruned_population, "pruning")
                
                all_candidates.extend(pruned_population)
            else:
                pruning_reflections = []

            # --- 长期反思更新 ---
            # 聚合所有操作的反思
            all_short_reflections = crossover_reflections + mutation_reflections + pruning_reflections
            self.long_term_reflection(all_short_reflections)

            # --- 精英保留 (Selection for Next Gen) ---
            # 对全部个体（父代 + 所有子代）进行排名，前 n 进入下一代
            self.population = self.elite_survival(all_candidates)
            
            # 更新迭代计数和日志
            self.update_iter()

        return self.best_code_overall, self.best_code_path_overall