-- Test-only script for ADR 0013 stage 1a fixtures. It is loaded instead of the real card script for
-- this code in the capture tool; the MyCard core's own writer produces MSG_CONFIRM_EXTRATOP.
function c83764718.initial_effect(c)
	local e=Effect.CreateEffect(c)
	e:SetType(EFFECT_TYPE_ACTIVATE)
	e:SetCode(EVENT_FREE_CHAIN)
	e:SetOperation(c83764718.op)
	c:RegisterEffect(e)
end
function c83764718.op(e,tp,eg,ep,ev,re,r,rp)
	Duel.ConfirmExtratop(tp,1)
end
