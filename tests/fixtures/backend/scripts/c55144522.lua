-- Test-only script for ADR 0013 stage 1a fixtures. It is loaded instead of the real card script for
-- this code in the capture tool; the MyCard core's own writer produces MSG_SHUFFLE_EXTRA.
function c55144522.initial_effect(c)
	local e=Effect.CreateEffect(c)
	e:SetType(EFFECT_TYPE_ACTIVATE)
	e:SetCode(EVENT_FREE_CHAIN)
	e:SetOperation(c55144522.op)
	c:RegisterEffect(e)
end
function c55144522.op(e,tp,eg,ep,ev,re,r,rp)
	Duel.ShuffleExtra(tp)
end
