# NoorPay taxonomy

This file is fixed by the instructor and is the same for every group. Do not change it: your pipeline is scored against these labels.

## Categories and routing table

| Category | Team | Meaning | Examples in train |
|---|---|---|---|
| `transfer_problem` | `payments` | Money moving into or out of the wallet: transfers, top-ups, deposits, money received. | 3086 |
| `card_problem` | `cards` | Physical, virtual or disposable cards: ordering, delivery, activation, PIN, declined or pending card payments and withdrawals. | 3648 |
| `fee_dispute` | `billing` | The customer contests an amount: fees, exchange rates, double charges, refunds. | 2257 |
| `account_access` | `accounts` | Getting into or managing the account: passcode, identity checks, personal details, closing the account. | 986 |
| `suspected_fraud` | `fraud` | A payment, withdrawal or debit the customer does not recognise, or a lost, stolen or compromised card or phone. | 986 |
| `other` | `general` | General questions that need no action on the account: limits, supported countries and currencies, exchange rates, ATMs. | 1471 |

## Urgency rules

- **high**: every `suspected_fraud` complaint (rule R2), and money that is missing or blocked right now.
- **low**: questions that only ask for information.
- **normal**: everything else.

Urgency follows the intent, as marked below: (H) high, (L) low, no mark normal.

## The 77 intents, by category

**suspected_fraud** (6): `card_payment_not_recognised` (H), `cash_withdrawal_not_recognised` (H), `compromised_card` (H), `direct_debit_payment_not_recognised` (H), `lost_or_stolen_card` (H), `lost_or_stolen_phone` (H)

**transfer_problem** (18): `automatic_top_up` (L), `balance_not_updated_after_bank_transfer` (H), `balance_not_updated_after_cheque_or_cash_deposit`, `beneficiary_not_allowed`, `cancel_transfer`, `declined_transfer`, `failed_transfer` (H), `pending_top_up`, `pending_transfer`, `receiving_money`, `top_up_by_cash_or_cheque` (L), `top_up_failed`, `top_up_reverted` (H), `topping_up_by_card` (L), `transfer_into_account`, `transfer_not_received_by_recipient` (H), `transfer_timing` (L), `verify_top_up`

**card_problem** (24): `activate_my_card`, `apple_pay_or_google_pay` (L), `card_about_to_expire` (L), `card_acceptance`, `card_arrival`, `card_delivery_estimate` (L), `card_linking`, `card_not_working`, `card_swallowed` (H), `change_pin`, `contactless_not_working`, `declined_card_payment`, `declined_cash_withdrawal`, `get_disposable_virtual_card` (L), `get_physical_card` (L), `getting_spare_card` (L), `getting_virtual_card` (L), `order_physical_card` (L), `pending_card_payment`, `pending_cash_withdrawal`, `pin_blocked` (H), `reverted_card_payment`, `virtual_card_not_working`, `wrong_amount_of_cash_received` (H)

**fee_dispute** (12): `card_payment_fee_charged`, `card_payment_wrong_exchange_rate`, `cash_withdrawal_charge`, `exchange_charge`, `extra_charge_on_statement`, `refund_not_showing_up`, `request_refund`, `top_up_by_bank_transfer_charge`, `top_up_by_card_charge`, `transaction_charged_twice` (H), `transfer_fee_charged`, `wrong_exchange_rate_for_cash_withdrawal`

**account_access** (7): `edit_personal_details`, `passcode_forgotten` (H), `terminate_account`, `unable_to_verify_identity`, `verify_my_identity`, `verify_source_of_funds`, `why_verify_identity` (L)

**other** (10): `age_limit` (L), `atm_support` (L), `country_support` (L), `disposable_card_limits` (L), `exchange_rate` (L), `exchange_via_app` (L), `fiat_currency_support` (L), `supported_cards_and_currencies` (L), `top_up_limits` (L), `visa_or_mastercard` (L)
