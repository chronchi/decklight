-- Test-only script for ADR 0013 stage 1a fixtures. It is loaded instead of the real card script for
-- this code in the capture tool; the MyCard core's own writer produces MSG_SWAP_GRAVE_DECK.
function c53129443.initial_effect(c)
	local e=Effect.CreateEffect(c)
	e:SetType(EFFECT_TYPE_ACTIVATE)
	e:SetCode(EVENT_FREE_CHAIN)
	e:SetOperation(c53129443.op)
	c:RegisterEffect(e)
end
function c53129443.op(e,tp,eg,ep,ev,re,r,rp)
	Duel.SwapDeckAndGrave(tp)
end
