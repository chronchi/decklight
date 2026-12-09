-- Test-only script for ADR 0013 stage 1a fixture P3. Activating it opens a chain (MyCard writes
-- MSG_CHAINING), and its operation special-summons one face-up and one face-down monster so both
-- MSG_SPSUMMONING positions come from the real writer.
function c59080.initial_effect(c)
	local e=Effect.CreateEffect(c)
	e:SetType(EFFECT_TYPE_ACTIVATE)
	e:SetCode(EVENT_FREE_CHAIN)
	e:SetOperation(c59080.op)
	c:RegisterEffect(e)
end
function c59080.op(e,tp,eg,ep,ev,re,r,rp)
	local a=Duel.CreateToken(tp,423706)
	if a then Duel.SpecialSummon(a,0,tp,tp,false,false,POS_FACEUP_ATTACK) end
	local b=Duel.CreateToken(tp,423706)
	if b then Duel.SpecialSummon(b,0,tp,tp,false,false,POS_FACEDOWN_DEFENSE) end
end
