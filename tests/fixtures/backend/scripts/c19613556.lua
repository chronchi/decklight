-- Test-only script for ADR 0013 stage 1a fixtures. MyCard's SetLP writer emits MSG_LPUPDATE.
function c19613556.initial_effect(c)
	local e=Effect.CreateEffect(c)
	e:SetType(EFFECT_TYPE_ACTIVATE)
	e:SetCode(EVENT_FREE_CHAIN)
	e:SetOperation(c19613556.op)
	c:RegisterEffect(e)
end
function c19613556.op(e,tp,eg,ep,ev,re,r,rp)
	Duel.SetLP(tp,7000)
end
