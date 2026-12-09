-- Test-only script for ADR 0013 stage 1a fixture P5. Its operation calls Duel.ShuffleHand and
-- Duel.ConfirmCards, the two Lua call sites that write MSG_SHUFFLE_HAND and MSG_CONFIRM_CARDS.
function c313513.initial_effect(c)
	local e=Effect.CreateEffect(c)
	e:SetType(EFFECT_TYPE_ACTIVATE)
	e:SetCode(EVENT_FREE_CHAIN)
	e:SetOperation(c313513.op)
	c:RegisterEffect(e)
end
function c313513.op(e,tp,eg,ep,ev,re,r,rp)
	Duel.ShuffleHand(1-tp)
	local g=Duel.GetFieldGroup(1-tp,LOCATION_HAND,0)
	Duel.ConfirmCards(tp,g)
end
