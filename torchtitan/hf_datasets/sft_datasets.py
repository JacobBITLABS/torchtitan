"""
Supervised Fine-Tuning (SFT) DataLoader with multi-format support.
Supports OpenAI standard format, ShareGPT, and custom formats.
"""

from typing import Any, Callable, Dict, List, Optional, Union
from torch.utils.data import Dataset
import copy

import torch

from functools import partial
from typing import Any, Callable

from datasets import Dataset, load_dataset
from datasets.distributed import split_dataset_by_node
from torch.distributed.checkpoint.stateful import Stateful
from torch.utils.data import IterableDataset

from torchtitan.components.dataloader import ParallelAwareDataloader
from torchtitan.components.tokenizer import BaseTokenizer
from torchtitan.config import JobConfig
from torchtitan.hf_datasets import DatasetConfig
from torchtitan.tools.logging import logger


def _process_dynaword_text(sample: dict[str, Any]) -> str:
    """Process C4 dataset sample text."""
    return sample["content"]

DATASETS = {
    "dynaword": DatasetConfig(
        path="HuggingFaceH4/Multilingual-Thinking",
        loader=lambda path: load_dataset(path, split="train"),
        sample_processor=_process_dynaword_text,
    )
}

def _validate_dataset(
    dataset_name: str, dataset_path: str | None = None
) -> tuple[str, Callable, Callable]:
    """Validate dataset name and path."""
    if dataset_name not in DATASETS:
        raise ValueError(
            f"Dataset {dataset_name} is not supported. "
            f"Supported datasets are: {list(DATASETS.keys())}"
        )

    config = DATASETS[dataset_name]
    path = dataset_path or config.path
    logger.info(f"Preparing {dataset_name} dataset from {path}")
    return path, config.loader, config.sample_processor

class SFTDataset(IterableDataset, Stateful):
    """
    Dataset for Supervised Fine-Tuning that supports multiple conversation formats.
    
    Supports:
    - OpenAI standard format (messages with role/content)
    - ShareGPT format
    - Alpaca format
    - Custom formats via transform functions
    
    Args:
        data: List of conversation examples
        tokenizer: Tokenizer instance with apply_chat_template method
        max_seq_len: Maximum sequence length
        train_on_input: Whether to compute loss on input/system tokens
        format_type: One of 'openai', 'sharegpt', 'alpaca', 'auto'
        message_transform: Optional function to transform messages before tokenization
    """
    def __init__(
        self,
        dataset_name: str,
        dataset_path: str | None,
        tokenizer: BaseTokenizer,
        max_seq_len: int = 8192,
        train_on_input: bool = False,
        format_type: str = "auto",
        message_transform: Optional[Callable] = None,
        dp_rank: int = 0,
        dp_world_size: int = 1,
    ) -> None:
        # Force lowercase for consistent comparison
        dataset_name = dataset_name.lower()

        path, dataset_loader, text_processor = _validate_dataset(
            dataset_name, dataset_path
        )
        ds = dataset_loader(path)

        self.dataset_name = dataset_name
        self._data = split_dataset_by_node(ds, dp_rank, dp_world_size)
        self._tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.train_on_input = train_on_input
        self.format_type = format_type
        self.message_transform = message_transform

        # start of of / end of turn tokens 
        self._start_of_turn_token = "<start_of_turn>" #tokenizer.get_start_of_turn_token()
        self._end_of_turn_token = "<end_of_turn>" # tokenizer.get_end_of_turn_token()

        # Variables for checkpointing
        self._sample_idx = 0
        self._token_buffer: list[int] = []
        self._label_buffer: list[int] = []

    def _get_data_iter(self):
        # For map-style datasets, resume by skipping to the correct index
        # For iterable-style datasets, the underlying iterator already points to the correct index
        if isinstance(self._data, Dataset):
            if self._sample_idx == len(self._data):
                return iter([])
            else:
                return iter(self._data.skip(self._sample_idx))

        return iter(self._data)
        
    def __iter__(self):
        """
        Iterate over tokenized sequences.
        
        Yields batches of (seq_len) tokens with corresponding labels.
        Handles checkpointing by maintaining token buffer state.
        """
        max_buffer_token_len = self.max_seq_len + 1  # +1 for next token prediction
        
        while True:
            for sample in self._get_data_iter():
                # Extract and process messages
                messages = self._extract_messages(sample)
                print("Extracted messages:", messages)

                # Apply custom transform if provided
                if self.message_transform:
                    messages = self.message_transform(messages)
                
                # Tokenize the conversation
                tokens, labels = self._tokenize_conversation(messages)
                
                # Add to buffer
                self._token_buffer.extend(tokens)
                self._label_buffer.extend(labels)
                self._sample_idx += 1
                
                # Yield complete sequences from buffer
                while len(self._token_buffer) >= max_buffer_token_len:
                    input_tokens = torch.LongTensor(
                        self._token_buffer[:max_buffer_token_len]
                    )
                    input_labels = torch.LongTensor(
                        self._label_buffer[:max_buffer_token_len]
                    )
                    
                    # Update buffers
                    self._token_buffer = self._token_buffer[max_buffer_token_len:]
                    self._label_buffer = self._label_buffer[max_buffer_token_len:]
                    
                    # Create input/label pairs (shift by 1 for next token prediction)
                    inputs = input_tokens[:-1] 
                    labels = input_labels[1:]

                    # attention mask
                    attention_mask = self.create_attention_mask(input_tokens[1:], pad_token_id=self._tokenizer.pad_token_id)

                    yield {"input_ids": inputs, "labels": labels, "attention_mask": attention_mask}

    def _tokenize_conversation(
        self, 
        messages: List[Dict[str, str]]
    ) -> tuple[List[int], List[int]]:
        """
        Tokenize conversation and create labels with masking.
        
        Returns:
            (tokens, labels) where labels mask non-assistant tokens with -100
        """
        if hasattr(self._tokenizer, "apply_chat_template"):
            # Use modern chat template tokenization
            full_tokens = self._tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=False, # do not add <|assistant|> as end -> for inference
                tokenize=True,
                return_tensors="pt"
            )
            # Create labels with masking for non-assistant content
            labels = self._create_masked_labels(messages, full_tokens)
            return full_tokens, labels
        else:
            # Fallback: simple text concatenation
            text = self._messages_to_text(messages, im_start=self._start_of_turn_token, im_end=self._end_of_turn_token)
            tokens = self._tokenizer.encode(text)

            labels = tokens if self.train_on_input else self._mask_input_tokens(tokens, messages)
            labels = torch.tensor(labels, dtype=torch.long)
            return tokens, labels
    
    def create_attention_mask(full_tokens, pad_token_id=None):
        """
        Create attention mask for the tokens.
        
        Args:
            full_tokens: Tensor of tokenized conversation
            pad_token_id: The padding token ID (if None, assumes no padding)
        
        Returns:
            attention_mask: Tensor with 1 for real tokens, 0 for padding
        """
        if pad_token_id is None:
            # No padding, all tokens are attended to
            return torch.ones_like(full_tokens)
        else:
            # Mask out padding tokens
            return (full_tokens != pad_token_id).long()

    def _detect_format(self, item: Dict[str, Any]) -> str:
        """Auto-detect the format of the conversation."""
        if "messages" in item:
            return "openai"
        elif "conversations" in item:
            return "sharegpt"
        elif "instruction" in item and "output" in item:
            return "alpaca"
        else:
            raise ValueError(f"Cannot detect format for item: {item.keys()}")
        
    def _extract_messages(self, item: Dict[str, Any]) -> List[Dict[str, str]]:
        """Extract messages from various formats into standard OpenAI format."""
        
        # Auto-detect format if needed
        format_type = self.format_type
        if format_type == "auto":
            format_type = self._detect_format(item)
        
        if format_type == "openai": # OpenAI standard format: {"messages": [{"role": "user", "content": "..."}]}
            return item.get("messages", [])
        
        elif format_type == "sharegpt": # ShareGPT format: {"conversations": [{"from": "human", "value": "..."}]}
            conversations = item.get("conversations", [])
            messages = []
            for conv in conversations:
                role = self._map_sharegpt_role(conv.get("from", ""))
                content = conv.get("value", "")
                messages.append({"role": role, "content": content})
            return messages
        
        elif format_type == "alpaca": # Alpaca format: {"instruction": "...", "input": "...", "output": "..."}s
            messages = []
        
            # System message if present
            if "system" in item:
                messages.append({"role": "system", "content": item["system"]})
            
            # Combine instruction and input
            user_content = item.get("instruction", "")
            if item.get("input"):
                user_content += f"\n\n{item['input']}"
            
            messages.append({"role": "user", "content": user_content})
            
            if "output" in item:
                messages.append({"role": "assistant", "content": item["output"]})
            
            return messages
        
        else:
            raise ValueError(f"Unknown format type: {format_type}")
        

    def _create_masked_labels(
        self, 
        messages: List[Dict[str, str]], 
        full_tokens: List[int]
    ) -> List[int]:
        """
        Given already tokenized full conversation, create labels by 
        re-tokenizing each message to find boundaries.
        """
        labels = torch.full_like(full_tokens, -100)
        current_pos = 0
        
        # Tokenize the full conversation up to each point
        for i, msg in enumerate(messages):
            # Get tokens up to and including this message
            tokens_up_to = self._tokenizer.apply_chat_template(
                messages[:i+1],
                add_generation_prompt=False,
                tokenize=True,
            )
            
            end_pos = len(tokens_up_to)
    
            # If assistant message, unmask this range
            if msg['role'] == 'assistant':
                labels[0, current_pos:end_pos] = full_tokens[0, current_pos:end_pos]
            
            current_pos = end_pos
        
        return labels

    
    def _mask_input_tokens(
        self, 
        tokens: List[int], 
        messages: List[Dict[str, str]]
    ) -> List[int]:
        """Fallback label masking when chat template is not available."""
        labels = copy.deepcopy(tokens)
        # Simple heuristic: mask first 60% of tokens
        mask_until = int(len(labels) * 0.6)
        for i in range(mask_until):
            labels[i] = -100
        return labels

    def _messages_to_text(self, messages: List[Dict[str, str]], im_start:str, im_end:str) -> str:
        """Convert messages to simple text format (fallback)."""
        text_parts = []
        
        for msg in messages:
            role = msg["role"].capitalize()
            content = msg["content"]
            text_parts.append(f"{im_start}{role}\n{content}{im_end}")
        return 
    
    def load_state_dict(self, state_dict):
        self._token_buffer = state_dict["token_buffer"]
        self._label_buffer = state_dict["label_buffer"]

        if isinstance(self._data, Dataset):
            self._sample_idx = state_dict["sample_idx"]
        else:
            assert "data" in state_dict
            self._data.load_state_dict(state_dict["data"])

    def state_dict(self):
        _state_dict = {"token_buffer": self._token_buffer, "label_buffer": self._label_buffer}

        if isinstance(self._data, Dataset):
            _state_dict["sample_idx"] = self._sample_idx
        else:
            # Save the iterable dataset's state to later efficiently resume from it
            # https://huggingface.co/docs/datasets/v3.5.0/en/stream#save-a-dataset-checkpoint-and-resume-iteration
            _state_dict["data"] = self._data.state_dict()

        return _state_dict


class SFTDataLoader:
    """
    DataLoader wrapper for SFT training with collation support.
    """
    
    def __init__(
        self,
        dataset: SFTDataset,
        batch_size: int,
        shuffle: bool = True,
        num_workers: int = 0,
        collate_fn: Optional[Callable] = None,
    ):
        from torch.utils.data import DataLoader
        
        if collate_fn is None:
            collate_fn = self.default_collate_fn
        
        self.dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            collate_fn=collate_fn,
        )
    
    @staticmethod
    def default_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Default collation function that pads sequences to the same length.
        """
        import torch
        
        # Find max length in batch
        max_len = max(len(item["tokens"]) for item in batch)
        
        # Pad sequences
        tokens = []
        labels = []
        
        for item in batch:
            token_len = len(item["tokens"])
            padding_len = max_len - token_len
            
            # Pad tokens (typically with pad_token_id, here using 0)
            padded_tokens = item["tokens"] + [0] * padding_len
            tokens.append(padded_tokens)
            
            # Pad labels (with -100 for ignored positions)
            padded_labels = item["labels"] + [-100] * padding_len
            labels.append(padded_labels)
        
        return {
            "tokens": torch.tensor(tokens, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
    
    def __iter__(self):
        return iter(self.dataloader)
    
    def __len__(self):
        return len(self.dataloader)


def build_sft_dataloader(
    dp_world_size: int,
    dp_rank: int,
    tokenizer: BaseTokenizer,
    job_config: JobConfig,
    infinite: bool = False,
):
    """Build a data loader for SFT datasets."""
    dataset_name = job_config.training.dataset
    dataset_path = job_config.training.dataset_path
    batch_size = job_config.training.local_batch_size
    seq_len = job_config.training.seq_len
    train_on_input = getattr(job_config.training, "train_on_input", False)
    format_type = getattr(job_config.training, "format_type", "auto") # "openai", sharegpt", "alpaca", "auto"  

    sft_dataset = SFTDataset(
        dataset_name=dataset_name,
        dataset_path=dataset_path,
        tokenizer=tokenizer,
        max_seq_len=seq_len,
        dp_rank=dp_rank,
        dp_world_size=dp_world_size,
        train_on_input=train_on_input,
        format_type=format_type,
    )
    
    return ParallelAwareDataloader(
        dataset=sft_dataset,
        dp_rank=dp_rank,
        dp_world_size=dp_world_size,
        batch_size=batch_size,
    )



# # Example usage
# def example_usage():
#     """
#     Example showing how to use the SFT dataloader with different formats.
#     """
    
#     # Example data in OpenAI format
#     openai_data = [
#         {
#             "messages": [
#                 {"role": "system", "content": "You are a helpful assistant."},
#                 {"role": "user", "content": "What is the capital of France?"},
#                 {"role": "assistant", "content": "The capital of France is Paris."},
#             ]
#         },
#         {
#             "messages": [
#                 {"role": "user", "content": "Explain quantum computing in simple terms."},
#                 {"role": "assistant", "content": "Quantum computing uses quantum mechanics..."},
#             ]
#         },
#     ]
    
#     # Example data in ShareGPT format
#     sharegpt_data = [
#         {
#             "conversations": [
#                 {"from": "human", "value": "Hello!"},
#                 {"from": "gpt", "value": "Hi there! How can I help you?"},
#             ]
#         },
#     ]
    
#     # Example data in Alpaca format
#     alpaca_data = [
#         {
#             "instruction": "Write a poem about the ocean.",
#             "input": "",
#             "output": "Waves crash upon the shore...",
#         },
#     ]
    
#     # Initialize dataset (you'll need a real tokenizer)
#     from transformers import AutoTokenizer
#     tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
    
#     dataset = SFTDataset(
#         data=openai_data,
#         tokenizer=tokenizer,
#         max_seq_len=2048,
#         train_on_input=False,
#         format_type="openai",
#     )
    
#     dataloader = SFTDataLoader(
#         dataset=dataset,
#         batch_size=4,
#         shuffle=True,
#     )
    
#     for batch in dataloader:
#         tokens = batch["tokens"]
#         labels = batch["labels"]
#         # Train your model here
#         print(f"Tokens: {tokens}")
#         print(f"Labels: {labels}")
#         print("--"*20)
    
#     print("SFT DataLoader ready to use!")


# if __name__ == "__main__":
#     example_usage()
