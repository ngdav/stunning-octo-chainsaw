# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared Vertex AI Memory Bank topic configuration (adapted from cross-session-memory)."""

from agentplatform.types import (
    ManagedTopicEnum,
    MemoryBankCustomizationConfig,
    MemoryBankCustomizationConfigMemoryTopic,
    MemoryBankCustomizationConfigMemoryTopicCustomMemoryTopic,
    MemoryBankCustomizationConfigMemoryTopicManagedMemoryTopic,
    ReasoningEngineContextSpecMemoryBankConfig,
)

memory_bank_config = ReasoningEngineContextSpecMemoryBankConfig(
    customization_configs=[
        MemoryBankCustomizationConfig(
            memory_topics=[
                MemoryBankCustomizationConfigMemoryTopic(
                    managed_memory_topic=MemoryBankCustomizationConfigMemoryTopicManagedMemoryTopic(
                        managed_topic_enum=ManagedTopicEnum.USER_PERSONAL_INFO,
                    ),
                ),
                MemoryBankCustomizationConfigMemoryTopic(
                    managed_memory_topic=MemoryBankCustomizationConfigMemoryTopicManagedMemoryTopic(
                        managed_topic_enum=ManagedTopicEnum.USER_PREFERENCES,
                    ),
                ),
                MemoryBankCustomizationConfigMemoryTopic(
                    managed_memory_topic=MemoryBankCustomizationConfigMemoryTopicManagedMemoryTopic(
                        managed_topic_enum=ManagedTopicEnum.EXPLICIT_INSTRUCTIONS,
                    ),
                ),
                MemoryBankCustomizationConfigMemoryTopic(
                    custom_memory_topic=MemoryBankCustomizationConfigMemoryTopicCustomMemoryTopic(
                        label="DIETARY_AND_KITCHEN_PROFILE",
                        description=(
                            "Food allergies, intolerances, dietary lifestyles "
                            "(vegetarian, vegan, keto, halal, kosher, gluten-free), "
                            "household serving size, disliked ingredients, favorite "
                            "cuisines, cooking skill level, and kitchen appliances."
                        ),
                    ),
                ),
            ],
        ),
    ],
)
